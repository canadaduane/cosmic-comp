// SPDX-License-Identifier: GPL-3.0-only
//! KMS backend integration for `libtouchpadphysics` (`COSMIC_TOUCHPAD_ENGINE=tpp`).
//!
//! Integration invariants verified on Pop!_OS 24.04 (`logind` + Smithay):
//! 1. Mute the touchpad in `libinput` (`SendEventsMode::DISABLED`) before calling
//!    `LibSeatSession::open()`, because `logind` `TakeDevice` allows one handle per session.
//! 2. Deduplicate `SurfaceCommand::SendFrames` by `sequence` to match `Common::send_frames()`,
//!    since `SurfaceThreadState` sends `SendFrames(sequence)` on both `redraw()` and `on_vblank()`.
//! 3. Emit non-zero scroll deltas and `Some(0.0)` `axis_stop` as separate `PointerAxis` events
//!    because Smithay overloads both into `PointerAxisEvent::amount(Axis) -> Option<f64>`.
//! 4. Cancel C engine momentum synchronously in keyboard/focus hooks, but defer Wayland
//!    dispatch via `calloop::insert_idle` so `SeatHandler::focus_changed` never re-locks
//!    Smithay's non-reentrant `KeyboardInternal` mutex.
//! 5. When `Event::ScrollStop` sets `suppress_client_fling`, follow `axis_stop` with
//!    cancelled `GestureHoldBegin`/`GestureHoldEnd` so Firefox APZ and GTK4 do not launch
//!    a duplicate fling; omit the synthetic hold when `suppress_client_fling` is false
//!    (natural momentum decay to rest).

use std::{
    collections::HashMap,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

use calloop::{Interest, Mode, PostAction, RegistrationToken, generic::Generic};
use cosmic_comp_config::input::{
    AccelProfile, ClickMethod, DeviceState, InputConfig, ScrollMethod, TapButtonMap,
};
use smithay::{
    backend::{
        input::{
            Axis, AxisRelativeDirection, AxisSource, ButtonState, Device, DeviceCapability, Event,
            GestureBeginEvent, GestureEndEvent, GestureHoldBeginEvent, GestureHoldEndEvent,
            GesturePinchBeginEvent, GesturePinchEndEvent, GesturePinchUpdateEvent,
            GestureSwipeBeginEvent, GestureSwipeEndEvent, GestureSwipeUpdateEvent, InputBackend,
            InputEvent, InputTime, PointerAxisEvent, PointerButtonEvent, PointerMotionEvent,
            UnusedEvent,
        },
        session::{Session, libseat::LibSeatSession},
    },
    input::keyboard::ModifiersState,
    output::Output,
    reexports::{
        input::{self, SendEventsMode},
        rustix::fs::OFlags,
        wayland_server::{Resource, backend::ObjectId},
    },
    utils::{Clock, Monotonic, Time},
    wayland::seat::WaylandFocus,
};
use touchpadphysics_linux::{
    AccelProfile as TppAccelProfile, AssistProbeStatus, ClickMethod as TppClickMethod,
    Config as TppConfig, DragLock as TppDragLock, Event as TppEvent, EventBatch,
    GESTURE_PX_PER_MM, LinuxDevice, LinuxDeviceOptions, LinuxDispatchStatus, LogFilter,
    PhysicsFlags as TppPhysicsFlags, ScrollMethod as TppScrollMethod,
    TapButtonMap as TppTapButtonMap, sysname_is_external_bus,
};
use touchpadphysics_trace::{TraceDeviceMeta, TraceHeatmapGeom, TraceRecorder};
use tracing::{info, warn};

use super::touchpad_trace::{
    TraceFileDumper, TraceTriggerSocket, emit_log_batch, log_filter_from_env,
    trace_recorder_from_env,
};

use crate::{
    config::{Config, input_config},
    input::InputBackendId,
    shell::SeatExt,
    state::{BackendData, State},
};

/// Returns true when the compositor was started with `COSMIC_TOUCHPAD_ENGINE=tpp`.
pub fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("COSMIC_TOUCHPAD_ENGINE")
            .map(|v| v.eq_ignore_ascii_case("tpp"))
            .unwrap_or(false)
    })
}

fn parse_env_bool_default_true(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
        None => true,
    }
}

/// Returns true unless the user explicitly disabled optional hardware sensor assist via
/// `COSMIC_TOUCHPAD_ASSIST=0|false|off`.
fn assist_is_enabled() -> bool {
    static ASSIST_ENABLED: OnceLock<bool> = OnceLock::new();
    *ASSIST_ENABLED.get_or_init(|| {
        parse_env_bool_default_true(std::env::var("COSMIC_TOUCHPAD_ASSIST").ok().as_deref())
    })
}

fn monotonic_now_ns() -> u64 {
    let dur: Duration = Clock::<Monotonic>::new().now().into();
    dur.as_nanos() as u64
}

fn time_to_ns(t: Time<Monotonic>) -> u64 {
    let dur: Duration = t.into();
    dur.as_nanos() as u64
}

fn input_time_from_ns(t_ns: u64) -> InputTime {
    InputTime::from_micros(t_ns / 1_000)
}

/// Thin Smithay `InputBackend` carrying events produced by `libtouchpadphysics`.
#[derive(Debug)]
pub struct TppBackend;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TppDevice {
    id: String,
    name: String,
    usb_id: Option<(u32, u32)>,
    syspath: Option<PathBuf>,
}

impl Device for TppDevice {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn has_capability(&self, capability: DeviceCapability) -> bool {
        matches!(
            capability,
            DeviceCapability::Pointer | DeviceCapability::Gesture
        )
    }

    fn usb_id(&self) -> Option<(u32, u32)> {
        self.usb_id
    }

    fn syspath(&self) -> Option<PathBuf> {
        self.syspath.clone()
    }
}

#[derive(Debug, Clone)]
pub struct TppPointerMotionEvent {
    device: TppDevice,
    time: InputTime,
    dx: f64,
    dy: f64,
}

impl Event<TppBackend> for TppPointerMotionEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl PointerMotionEvent<TppBackend> for TppPointerMotionEvent {
    fn delta_x(&self) -> f64 {
        self.dx
    }

    fn delta_y(&self) -> f64 {
        self.dy
    }

    fn delta_x_unaccel(&self) -> f64 {
        self.dx
    }

    fn delta_y_unaccel(&self) -> f64 {
        self.dy
    }
}

#[derive(Debug, Clone)]
pub struct TppPointerButtonEvent {
    device: TppDevice,
    time: InputTime,
    button_code: u32,
    state: ButtonState,
}

impl Event<TppBackend> for TppPointerButtonEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl PointerButtonEvent<TppBackend> for TppPointerButtonEvent {
    fn button_code(&self) -> u32 {
        self.button_code
    }

    fn state(&self) -> ButtonState {
        self.state
    }
}

#[derive(Debug, Clone)]
pub struct TppPointerAxisEvent {
    device: TppDevice,
    time: InputTime,
    horizontal: Option<f64>,
    vertical: Option<f64>,
    natural_scroll: bool,
}

impl Event<TppBackend> for TppPointerAxisEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl PointerAxisEvent<TppBackend> for TppPointerAxisEvent {
    fn amount(&self, axis: Axis) -> Option<f64> {
        match axis {
            Axis::Horizontal => self.horizontal,
            Axis::Vertical => self.vertical,
        }
    }

    fn amount_v120(&self, _axis: Axis) -> Option<f64> {
        None
    }

    fn source(&self) -> AxisSource {
        AxisSource::Finger
    }

    fn relative_direction(&self, _axis: Axis) -> AxisRelativeDirection {
        if self.natural_scroll {
            AxisRelativeDirection::Inverted
        } else {
            AxisRelativeDirection::Identical
        }
    }
}

#[derive(Debug, Clone)]
pub struct TppGestureSwipeBeginEvent {
    device: TppDevice,
    time: InputTime,
    fingers: u32,
}

impl Event<TppBackend> for TppGestureSwipeBeginEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureBeginEvent<TppBackend> for TppGestureSwipeBeginEvent {
    fn fingers(&self) -> u32 {
        self.fingers
    }
}

impl GestureSwipeBeginEvent<TppBackend> for TppGestureSwipeBeginEvent {}

#[derive(Debug, Clone)]
pub struct TppGestureSwipeUpdateEvent {
    device: TppDevice,
    time: InputTime,
    dx: f64,
    dy: f64,
}

impl Event<TppBackend> for TppGestureSwipeUpdateEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureSwipeUpdateEvent<TppBackend> for TppGestureSwipeUpdateEvent {
    fn delta_x(&self) -> f64 {
        self.dx
    }

    fn delta_y(&self) -> f64 {
        self.dy
    }
}

#[derive(Debug, Clone)]
pub struct TppGestureSwipeEndEvent {
    device: TppDevice,
    time: InputTime,
    cancelled: bool,
}

impl Event<TppBackend> for TppGestureSwipeEndEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureEndEvent<TppBackend> for TppGestureSwipeEndEvent {
    fn cancelled(&self) -> bool {
        self.cancelled
    }
}

impl GestureSwipeEndEvent<TppBackend> for TppGestureSwipeEndEvent {}

#[derive(Debug, Clone)]
pub struct TppGesturePinchBeginEvent {
    device: TppDevice,
    time: InputTime,
    fingers: u32,
}

impl Event<TppBackend> for TppGesturePinchBeginEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureBeginEvent<TppBackend> for TppGesturePinchBeginEvent {
    fn fingers(&self) -> u32 {
        self.fingers
    }
}

impl GesturePinchBeginEvent<TppBackend> for TppGesturePinchBeginEvent {}

#[derive(Debug, Clone)]
pub struct TppGesturePinchUpdateEvent {
    device: TppDevice,
    time: InputTime,
    dx: f64,
    dy: f64,
    scale: f64,
    rotation: f64,
}

impl Event<TppBackend> for TppGesturePinchUpdateEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GesturePinchUpdateEvent<TppBackend> for TppGesturePinchUpdateEvent {
    fn delta_x(&self) -> f64 {
        self.dx
    }

    fn delta_y(&self) -> f64 {
        self.dy
    }

    fn scale(&self) -> f64 {
        self.scale
    }

    fn rotation(&self) -> f64 {
        self.rotation
    }
}

#[derive(Debug, Clone)]
pub struct TppGesturePinchEndEvent {
    device: TppDevice,
    time: InputTime,
    cancelled: bool,
}

impl Event<TppBackend> for TppGesturePinchEndEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureEndEvent<TppBackend> for TppGesturePinchEndEvent {
    fn cancelled(&self) -> bool {
        self.cancelled
    }
}

impl GesturePinchEndEvent<TppBackend> for TppGesturePinchEndEvent {}

#[derive(Debug, Clone)]
pub struct TppGestureHoldBeginEvent {
    device: TppDevice,
    time: InputTime,
    fingers: u32,
}

impl Event<TppBackend> for TppGestureHoldBeginEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureBeginEvent<TppBackend> for TppGestureHoldBeginEvent {
    fn fingers(&self) -> u32 {
        self.fingers
    }
}

impl GestureHoldBeginEvent<TppBackend> for TppGestureHoldBeginEvent {}

#[derive(Debug, Clone)]
pub struct TppGestureHoldEndEvent {
    device: TppDevice,
    time: InputTime,
    cancelled: bool,
}

impl Event<TppBackend> for TppGestureHoldEndEvent {
    fn time(&self) -> InputTime {
        self.time
    }

    fn device(&self) -> TppDevice {
        self.device.clone()
    }
}

impl GestureEndEvent<TppBackend> for TppGestureHoldEndEvent {
    fn cancelled(&self) -> bool {
        self.cancelled
    }
}

impl GestureHoldEndEvent<TppBackend> for TppGestureHoldEndEvent {}

impl InputBackend for TppBackend {
    type Device = TppDevice;
    type KeyboardKeyEvent = UnusedEvent;
    type PointerAxisEvent = TppPointerAxisEvent;
    type PointerButtonEvent = TppPointerButtonEvent;
    type PointerMotionEvent = TppPointerMotionEvent;
    type PointerMotionAbsoluteEvent = UnusedEvent;
    type GestureSwipeBeginEvent = TppGestureSwipeBeginEvent;
    type GestureSwipeUpdateEvent = TppGestureSwipeUpdateEvent;
    type GestureSwipeEndEvent = TppGestureSwipeEndEvent;
    type GesturePinchBeginEvent = TppGesturePinchBeginEvent;
    type GesturePinchUpdateEvent = TppGesturePinchUpdateEvent;
    type GesturePinchEndEvent = TppGesturePinchEndEvent;
    type GestureHoldBeginEvent = TppGestureHoldBeginEvent;
    type GestureHoldEndEvent = TppGestureHoldEndEvent;
    type TouchDownEvent = UnusedEvent;
    type TouchUpEvent = UnusedEvent;
    type TouchMotionEvent = UnusedEvent;
    type TouchCancelEvent = UnusedEvent;
    type TouchFrameEvent = UnusedEvent;
    type TabletToolAxisEvent = UnusedEvent;
    type TabletToolProximityEvent = UnusedEvent;
    type TabletToolTipEvent = UnusedEvent;
    type TabletToolButtonEvent = UnusedEvent;
    type TabletPadButtonEvent = UnusedEvent;
    type TabletPadRingEvent = UnusedEvent;
    type TabletPadStripEvent = UnusedEvent;
    type SwitchToggleEvent = UnusedEvent;
    type SpecialEvent = UnusedEvent;
}

/// Closes libseat device handles via `LibSeatSession::close` on drop.
struct SessionFd {
    fd: Option<OwnedFd>,
    session: LibSeatSession,
}

impl SessionFd {
    fn open(
        mut session: LibSeatSession,
        devnode: &Path,
    ) -> Result<Self, <LibSeatSession as Session>::Error> {
        let fd = session.open(devnode, OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC)?;
        Ok(Self {
            fd: Some(fd),
            session,
        })
    }
}

impl AsFd for SessionFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_ref().expect("SessionFd dropped").as_fd()
    }
}

impl Drop for SessionFd {
    fn drop(&mut self) {
        if let Some(fd) = self.fd.take() {
            let _ = self.session.close(fd);
        }
    }
}

struct TppDeviceState {
    libinput_device: input::Device,
    devnode: PathBuf,
    device: TppDevice,
    last_config: TppConfig,
    last_heatmap_geom: Option<TraceHeatmapGeom>,
    last_refresh_period_ns: u64,
    runtime: LinuxDevice<SessionFd>,
    reactor_token: Option<RegistrationToken>,
}

#[derive(Debug, Default, PartialEq, Eq)]
enum TrackedPointerFocus<T = ObjectId> {
    #[default]
    Idle,
    Active(Option<T>),
}

impl<T: PartialEq> TrackedPointerFocus<T> {
    fn arm(&mut self, cur: Option<T>) {
        *self = Self::Active(cur);
    }

    fn clear(&mut self) {
        *self = Self::Idle;
    }

    fn sync(&mut self, cur: Option<T>) -> bool {
        match self {
            Self::Idle => {
                *self = Self::Active(cur);
                false
            }
            Self::Active(prev) => {
                let changed = *prev != cur;
                *prev = cur;
                changed
            }
        }
    }
}

enum TraceState {
    Disabled,
    PendingBind {
        recorder: TraceRecorder,
        dumper: TraceFileDumper,
    },
    Active {
        recorder: TraceRecorder,
        dumper: TraceFileDumper,
        _socket_token: RegistrationToken,
    },
}

impl TraceState {
    fn from_env() -> Self {
        match trace_recorder_from_env() {
            Some((recorder, dumper)) => Self::PendingBind { recorder, dumper },
            None => Self::Disabled,
        }
    }

    fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    fn recorder_mut(&mut self) -> Option<&mut TraceRecorder> {
        match self {
            Self::Active { recorder, .. } => Some(recorder),
            Self::Disabled | Self::PendingBind { .. } => None,
        }
    }

    fn active_mut(&mut self) -> Option<(&TraceRecorder, &mut TraceFileDumper)> {
        match self {
            Self::Active {
                recorder, dumper, ..
            } => Some((recorder, dumper)),
            Self::Disabled | Self::PendingBind { .. } => None,
        }
    }
}

pub(super) struct TppManager {
    devices: HashMap<String, TppDeviceState>,
    external_mice: HashMap<String, input::DeviceGroup>,
    log_filter: LogFilter,
    trace: TraceState,
    last_send_frames_seq: Option<(String, usize)>,
    tracked_pointer_focus: TrackedPointerFocus,
    last_physics_flags: TppPhysicsFlags,
}

impl Default for TppManager {
    fn default() -> Self {
        Self {
            devices: HashMap::new(),
            external_mice: HashMap::new(),
            log_filter: log_filter_from_env(),
            trace: TraceState::from_env(),
            last_send_frames_seq: None,
            tracked_pointer_focus: TrackedPointerFocus::Idle,
            last_physics_flags: TppPhysicsFlags::NONE,
        }
    }
}

fn flush_device_logs(
    sysname: &str,
    dev: &mut TppDeviceState,
    filter: &LogFilter,
    mut trace: Option<&mut TraceRecorder>,
    fallback_t_ns: u64,
) {
    if !filter.is_enabled() && trace.is_none() {
        return;
    }
    dev.runtime.drain_logs_all(|batch| {
        emit_log_batch(sysname, filter, batch, trace.as_deref_mut(), fallback_t_ns);
    });
}

fn build_devices_meta(devices: &HashMap<String, TppDeviceState>) -> Vec<TraceDeviceMeta> {
    devices
        .iter()
        .map(|(sysname, dev)| TraceDeviceMeta {
            sysname: sysname.clone(),
            name: dev.device.name.clone(),
            dev_info: dev.runtime.device_info(),
            config: dev.last_config,
            assist_driver: dev.runtime.assist_driver_name().map(str::to_string),
            heatmap_geom: dev.last_heatmap_geom,
        })
        .collect()
}

impl std::fmt::Debug for TppManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TppManager")
            .field("device_count", &self.devices.len())
            .field("external_mouse_count", &self.external_mice.len())
            .finish()
    }
}

impl TppManager {
    pub fn has_external_mouse_for(&self, touchpad_group: &input::DeviceGroup) -> bool {
        self.external_mice
            .values()
            .any(|group| group != touchpad_group)
    }

    pub fn any_needs_tick(&self) -> bool {
        self.devices
            .values()
            .any(|d| d.runtime.is_enabled() && d.runtime.need_vsync_tick())
    }

    fn should_tick_sequence(&mut self, output_name: &str, sequence: usize) -> bool {
        if let Some((ref last_out, last_seq)) = self.last_send_frames_seq
            && last_out == output_name
            && last_seq == sequence
        {
            return false;
        }
        self.last_send_frames_seq = Some((output_name.to_string(), sequence));
        true
    }
}

fn is_external_mouse_device(device: &input::Device) -> bool {
    device.has_capability(input::DeviceCapability::Pointer)
        && device.config_tap_finger_count() == 0
        && !device.has_capability(input::DeviceCapability::TabletTool)
        && sysname_is_external_bus(device.sysname())
}

fn tpp_config_from_cosmic(
    device_config: Option<&InputConfig>,
    default_config: &InputConfig,
    has_external_mouse: bool,
) -> (TppConfig, bool) {
    let mut cfg = TppConfig::default();

    let disabled = match device_config.unwrap_or(default_config).state {
        DeviceState::Enabled => false,
        DeviceState::Disabled => true,
        DeviceState::DisabledOnExternalMouse => has_external_mouse,
    };

    if let Some((accel, _)) =
        input_config::get_config(device_config, default_config, |x| x.acceleration.as_ref())
    {
        if accel.speed.is_finite() {
            cfg.pointer_scale = (1.0_f64 + 0.5 * accel.speed).clamp(0.4, 2.0);
        }
        if let Some(profile) = accel.profile {
            cfg.accel_profile = match profile {
                AccelProfile::Flat => TppAccelProfile::Flat,
                AccelProfile::Adaptive => TppAccelProfile::Adaptive,
                _ => cfg.accel_profile,
            };
        }
    }

    if let Some((method, _)) =
        input_config::get_config(device_config, default_config, |x| x.click_method)
    {
        cfg.click_method = match method {
            ClickMethod::Clickfinger => TppClickMethod::Clickfinger,
            ClickMethod::ButtonAreas => TppClickMethod::ButtonAreas,
            _ => cfg.click_method,
        };
    }

    if let Some((dwt, _)) =
        input_config::get_config(device_config, default_config, |x| x.disable_while_typing)
    {
        cfg.disable_while_typing = dwt;
    }

    if let Some((left_handed, _)) =
        input_config::get_config(device_config, default_config, |x| x.left_handed)
    {
        cfg.left_handed = left_handed;
    }

    if let Some((middle_emulation, _)) =
        input_config::get_config(device_config, default_config, |x| x.middle_button_emulation)
    {
        cfg.middle_button_emulation = middle_emulation;
    }

    if let Some((scroll, _)) =
        input_config::get_config(device_config, default_config, |x| x.scroll_config.as_ref())
    {
        if let Some(method) = scroll.method {
            cfg.scroll_method = match method {
                ScrollMethod::TwoFinger => TppScrollMethod::TwoFinger,
                ScrollMethod::Edge => TppScrollMethod::Edge,
                ScrollMethod::NoScroll => TppScrollMethod::None,
                _ => cfg.scroll_method,
            };
        }
        if let Some(natural) = scroll.natural_scroll {
            cfg.natural_scroll = natural;
        }
        if let Some(factor) = scroll.scroll_factor
            && factor.is_finite()
            && factor > 0.0
        {
            cfg.scroll_scale = factor;
        }
    }

    if let Some((tap, _)) =
        input_config::get_config(device_config, default_config, |x| x.tap_config.as_ref())
    {
        cfg.tap_to_click = tap.enabled;
        cfg.tap_drag = tap.enabled && tap.drag;
        cfg.tap_drag_lock = if tap.enabled && tap.drag && tap.drag_lock {
            TppDragLock::Timeout
        } else {
            TppDragLock::None
        };
        if let Some(button_map) = tap.button_map {
            cfg.tap_button_map = match button_map {
                TapButtonMap::LeftRightMiddle => TppTapButtonMap::LeftRightMiddle,
                TapButtonMap::LeftMiddleRight => TppTapButtonMap::LeftMiddleRight,
                _ => cfg.tap_button_map,
            };
        }
    }

    if let Ok(raw) = std::env::var("COSMIC_TOUCHPAD_CONFIG") {
        let res = cfg.apply_overrides(&raw);
        if res.rejected > 0 {
            warn!(
                applied = res.applied,
                rejected = res.rejected,
                "Ignored invalid COSMIC_TOUCHPAD_CONFIG entries"
            );
        }
    }

    (cfg, disabled)
}

fn device_config_for_libinput(
    config: &Config,
    libinput_dev: &input::Device,
    has_external_mouse: bool,
) -> (TppConfig, bool) {
    let (dev_cfg, def_cfg) = config.get_device_config(libinput_dev);
    tpp_config_from_cosmic(dev_cfg.as_ref(), def_cfg, has_external_mouse)
}

fn active_output_refresh_duration(state: &State) -> Duration {
    let output = state.active_pointer_output();
    if let Some(output) = output
        && let Some(mode) = output.current_mode()
        && mode.refresh > 0
    {
        // Smithay Mode.refresh is in millihertz (e.g. 59940 for 59.94 Hz).
        let period_ns = 1_000_000_000_000u64 / (mode.refresh as u64);
        return Duration::from_nanos(period_ns.clamp(4_000_000, 33_333_333));
    }
    Duration::from_nanos(16_666_667)
}

fn tpp_physics_flags_from_smithay(modifiers: ModifiersState) -> TppPhysicsFlags {
    if modifiers.ctrl || modifiers.alt || modifiers.logo {
        TppPhysicsFlags::MOMENTUM_BRAKE
    } else {
        TppPhysicsFlags::NONE
    }
}

impl State {
    pub(crate) fn active_pointer_output(&self) -> Option<Output> {
        let shell = self.common.shell.read();
        let seat = shell.seats.last_active();
        Some(seat.active_output())
    }

    fn current_pointer_focus_id(&self) -> Option<ObjectId> {
        let shell = self.common.shell.read();
        let seat = shell.seats.last_active();
        seat.get_pointer()
            .and_then(|p| p.current_focus())
            .and_then(|f| f.wl_surface().map(|s| s.id()))
    }

    fn register_tpp_device_source(
        &mut self,
        sysname: String,
        reactor_fd: OwnedFd,
    ) -> Option<RegistrationToken> {
        let source = Generic::new(reactor_fd, Interest::READ, Mode::Level);
        let loop_handle = self.common.event_loop_handle.clone();
        match loop_handle.insert_source(source, move |_, _, state| {
            let action = state.handle_tpp_device_readable(&sysname);
            Ok(action)
        }) {
            Ok(token) => Some(token),
            Err(err) => {
                warn!(?err, "Failed to register touchpadphysics linux device source");
                None
            }
        }
    }

    fn schedule_tpp_render(&mut self) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        if let Some(output) = self.active_pointer_output() {
            self.backend.kms().schedule_render(&output);
        }
    }

    fn sync_pointer_focus_for_tpp(&mut self) {
        let cur_focus = self.current_pointer_focus_id();
        let focus_changed = self
            .backend
            .kms()
            .touchpad_physics
            .tracked_pointer_focus
            .sync(cur_focus);
        if focus_changed {
            self.notify_touchpad_physics_focus_changed();
        }
    }

    fn sync_tracked_focus_idle(&mut self) {
        let mgr = &mut self.backend.kms().touchpad_physics;
        if !mgr.any_needs_tick() {
            mgr.tracked_pointer_focus.clear();
        }
    }

    fn activate_tpp_trace_socket(&mut self) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        let (recorder, dumper) = {
            let trace = &mut self.backend.kms().touchpad_physics.trace;
            match std::mem::replace(trace, TraceState::Disabled) {
                TraceState::PendingBind { recorder, dumper } => (recorder, dumper),
                other => {
                    *trace = other;
                    return;
                }
            }
        };
        let Some(socket) = TraceTriggerSocket::bind_default() else {
            // Stay Disabled so we never buffer undumpable heatmaps or retry on hotplug.
            return;
        };
        let source = Generic::new(socket, Interest::READ, Mode::Level);
        let loop_handle = self.common.event_loop_handle.clone();
        match loop_handle.insert_source(source, move |_, sock, state| {
            let now_ns = monotonic_now_ns();
            sock.handle_readable(|note| {
                if !matches!(state.backend, BackendData::Kms(_)) {
                    return Err(super::touchpad_trace::DumpError::Io(
                        std::io::Error::other("kms backend unavailable"),
                    ));
                }
                let mgr = &mut state.backend.kms().touchpad_physics;
                let meta = build_devices_meta(&mgr.devices);
                let Some((recorder, dumper)) = mgr.trace.active_mut() else {
                    return Err(super::touchpad_trace::DumpError::Io(
                        std::io::Error::other("trace recorder disabled"),
                    ));
                };
                match dumper.try_dump_rate_limited(recorder, &meta, note, now_ns) {
                    Ok(path) => {
                        info!(
                            path = %path.display(),
                            note = note.unwrap_or(""),
                            "Saved touchpadphysics trace dump"
                        );
                        Ok(path)
                    }
                    Err(err) => Err(err),
                }
            });
            Ok(PostAction::Continue)
        }) {
            Ok(token) => {
                self.backend.kms().touchpad_physics.trace = TraceState::Active {
                    recorder,
                    dumper,
                    _socket_token: token,
                };
            }
            Err(err) => {
                warn!(
                    ?err,
                    "Failed to register touchpad trace trigger socket; disabling trace recorder"
                );
            }
        }
    }

    /// Claim a libinput touchpad device for `libtouchpadphysics` when enabled.
    /// Non-touchpad devices are inspected for external-mouse tracking and left to libinput.
    /// Returns true if claimed (caller must not register the muted libinput handle on the seat).
    pub(crate) fn attach_tpp_device(&mut self, device: &mut input::Device) -> bool {
        if !is_enabled() {
            return false;
        }
        if device.config_tap_finger_count() == 0 {
            self.note_tpp_libinput_device_added(device);
            return false;
        }

        let sysname = device.sysname().to_string();
        let devnode = Path::new("/dev/input").join(&sysname);
        let has_external_mouse = self
            .backend
            .kms()
            .touchpad_physics
            .has_external_mouse_for(&device.device_group());
        let (tpp_cfg, disabled) =
            device_config_for_libinput(&self.common.config, device, has_external_mouse);
        // Query physical size from libinput before muting so libinput size quirks apply to both decoder and engine.
        let libinput_size_mm = device.size();

        // On VT resume, libinput may re-emit DeviceAdded after resume_touchpad_physics()
        // already reopened this sysname. Tear down any existing calloop token/runtime first
        // so we never leak a libseat handle or duplicate the calloop reader.
        let existing_device: Option<TppDevice> = {
            let kms = self.backend.kms();
            kms.touchpad_physics
                .devices
                .remove(&sysname)
                .map(|mut existing| {
                    if let Some(old_token) = existing.reactor_token.take() {
                        self.common.event_loop_handle.remove(old_token);
                    }
                    existing.device
                })
        };

        // Mute the device in libinput first so libinput closes its logind/libseat fd
        // before we open the same devnode through LibSeatSession.
        let muted = device
            .config_send_events_set_mode(SendEventsMode::DISABLED)
            .inspect_err(|err| {
                warn!(
                    ?err,
                    name = %device.name(),
                    "Failed to mute libinput touchpad; falling back to libinput"
                );
            })
            .is_ok();

        let refresh_period_ns = active_output_refresh_duration(self).as_nanos() as u64;
        let setup = if muted {
            let res = (|| {
                let session = self.backend.kms().session.clone();
                let session_fd = match SessionFd::open(session, &devnode) {
                    Ok(fd) => fd,
                    Err(err) => {
                        warn!(
                            ?err,
                            path = %devnode.display(),
                            "Failed to open touchpad via libseat; falling back to libinput"
                        );
                        return None;
                    }
                };

                let opts = LinuxDeviceOptions {
                    vsync_refresh_period_ns: refresh_period_ns,
                    enable_hardware_assist: assist_is_enabled(),
                    start_disabled: disabled,
                    ..LinuxDeviceOptions::default()
                }
                .with_size_override(libinput_size_mm);

                let mut runtime = match LinuxDevice::new(session_fd, &sysname, opts, Some(tpp_cfg))
                {
                    Ok(rt) => rt,
                    Err((err, _session_fd)) => {
                        warn!(
                            error = %err,
                            path = %devnode.display(),
                            "Failed to initialize libtouchpadphysics-linux device; falling back to libinput"
                        );
                        return None;
                    }
                };

                let dev_info = runtime.device_info();
                match runtime.assist_probe_result().status {
                    AssistProbeStatus::Ok => {
                        info!(
                            name = %device.name(),
                            driver = runtime.assist_driver_name().unwrap_or(""),
                            firmware_deadband_mm = dev_info.firmware_deadband_mm,
                            "Attached libtouchpadphysics hardware assist"
                        );
                    }
                    AssistProbeStatus::NoPermission => {
                        info!(
                            name = %device.name(),
                            path = %devnode.display(),
                            "Supported touchpad sensor assist found, but hidraw access was denied (missing udev uaccess rule); continuing on evdev"
                        );
                    }
                    AssistProbeStatus::IoError => {
                        warn!(
                            name = %device.name(),
                            sysname = %sysname,
                            "Hardware sensor assist probe failed with I/O error; continuing on evdev"
                        );
                    }
                    AssistProbeStatus::InvalidArgs => {
                        warn!(
                            name = %device.name(),
                            sysname = %sysname,
                            "Hardware sensor assist probe rejected device info or sysname; continuing on evdev"
                        );
                    }
                    AssistProbeStatus::Unsupported | AssistProbeStatus::Disabled => {}
                }

                // Resolve PendingBind -> Active (or Disabled on bind failure) before enabling
                // capture rings and trace-level engine logging.
                self.activate_tpp_trace_socket();
                let (trace_enabled, log_level, log_mask, live_flags) = {
                    let mgr = &self.backend.kms().touchpad_physics;
                    let te = mgr.trace.is_active();
                    let (lvl, mask) = mgr.log_filter.effective_c_filter(te);
                    (te, lvl, mask, mgr.last_physics_flags)
                };
                if !disabled {
                    let _ = runtime.set_physics_flags(live_flags);
                }
                runtime.set_log_filter(log_level, log_mask);
                if trace_enabled {
                    let _ = runtime.set_evdev_capture(true);
                    let _ = runtime.set_telemetry_capture(true);
                    if runtime.assist_driver_name().is_some()
                        && !runtime.set_assist_raw_capture(true)
                    {
                        warn!(
                            name = %device.name(),
                            "Failed to enable raw heatmap capture for touchpad trace"
                        );
                    }
                }

                let tpp_device = TppDevice {
                    id: format!("tpp:{sysname}"),
                    name: device.name().to_string(),
                    usb_id: Some((device.id_product(), device.id_vendor())),
                    syspath: Some(devnode.clone()),
                };

                let dup_fd = runtime.as_fd().try_clone_to_owned().ok()?;
                let token = self.register_tpp_device_source(sysname.clone(), dup_fd)?;
                Some((tpp_device, dev_info, runtime, token))
            })();
            if res.is_none() {
                // `session_fd` / `runtime` dropped inside the closure above, releasing the
                // libseat fd before re-enabling libinput.
                let _ = device.config_send_events_set_mode(SendEventsMode::ENABLED);
            }
            res
        } else {
            None
        };

        let Some((tpp_device, dev_info, runtime, token)) = setup else {
            if let Some(old_device) = existing_device {
                self.sync_tracked_focus_idle();
                self.process_input_event(
                    InputEvent::<TppBackend>::DeviceRemoved { device: old_device },
                    InputBackendId::Normal,
                );
            }
            return false;
        };

        info!(
            name = %device.name(),
            path = %devnode.display(),
            width_mm = dev_info.width_mm,
            height_mm = dev_info.height_mm,
            clickpad = dev_info.is_clickpad,
            "Claimed touchpad for libtouchpadphysics"
        );

        self.backend.kms().touchpad_physics.devices.insert(
            sysname,
            TppDeviceState {
                libinput_device: device.clone(),
                devnode,
                device: tpp_device.clone(),
                last_config: tpp_cfg,
                last_heatmap_geom: None,
                last_refresh_period_ns: refresh_period_ns,
                runtime,
                reactor_token: Some(token),
            },
        );

        if existing_device.is_none() {
            self.process_input_event(
                InputEvent::<TppBackend>::DeviceAdded { device: tpp_device },
                InputBackendId::Normal,
            );
        }
        true
    }

    pub(crate) fn detach_tpp_device(&mut self, device: &input::Device) -> bool {
        let sysname = device.sysname().to_string();
        let removed = self.backend.kms().touchpad_physics.devices.remove(&sysname);
        let Some(mut state) = removed else {
            self.note_tpp_libinput_device_removed(device);
            return false;
        };

        if let Some(token) = state.reactor_token.take() {
            self.common.event_loop_handle.remove(token);
        }
        let now_ns = monotonic_now_ns();
        let (batch, _session_fd) = state.runtime.suspend();
        {
            let mgr = &mut self.backend.kms().touchpad_physics;
            if let Some(trace) = mgr.trace.recorder_mut() {
                trace.record_tpp_events(now_ns, &sysname, &batch);
            }
            flush_device_logs(
                &sysname,
                &mut state,
                &mgr.log_filter,
                mgr.trace.recorder_mut(),
                now_ns,
            );
            if !mgr.any_needs_tick() {
                mgr.tracked_pointer_focus.clear();
            }
        }
        let dispatched = self.dispatch_tpp_events(
            &state.device,
            state.last_config.natural_scroll,
            now_ns,
            batch,
        );
        if dispatched {
            self.schedule_tpp_render();
        }
        self.process_input_event(
            InputEvent::<TppBackend>::DeviceRemoved {
                device: state.device,
            },
            InputBackendId::Normal,
        );
        true
    }

    fn note_tpp_libinput_device_added(&mut self, device: &input::Device) {
        if !is_enabled() || !is_external_mouse_device(device) {
            return;
        }
        let sysname = device.sysname().to_string();
        let group = device.device_group();
        let changed = {
            let mgr = &mut self.backend.kms().touchpad_physics;
            mgr.external_mice.insert(sysname, group.clone()).as_ref() != Some(&group)
        };
        if changed && !self.backend.kms().touchpad_physics.devices.is_empty() {
            self.update_touchpad_physics_config();
        }
    }

    fn note_tpp_libinput_device_removed(&mut self, device: &input::Device) {
        if !is_enabled() {
            return;
        }
        let removed = self
            .backend
            .kms()
            .touchpad_physics
            .external_mice
            .remove(device.sysname())
            .is_some();
        if removed && !self.backend.kms().touchpad_physics.devices.is_empty() {
            self.update_touchpad_physics_config();
        }
    }

    pub(crate) fn pause_touchpad_physics(&mut self) {
        let now_ns = monotonic_now_ns();
        let tokens = {
            let mgr = &mut self.backend.kms().touchpad_physics;
            let mut tokens = Vec::new();
            for (sysname, dev) in mgr.devices.iter_mut() {
                if let Some(token) = dev.reactor_token.take() {
                    tokens.push(token);
                }
                let (_batch, _session_fd) = dev.runtime.suspend();
                flush_device_logs(
                    sysname,
                    dev,
                    &mgr.log_filter,
                    mgr.trace.recorder_mut(),
                    now_ns,
                );
            }
            mgr.last_send_frames_seq = None;
            mgr.tracked_pointer_focus.clear();
            mgr.last_physics_flags = TppPhysicsFlags::NONE;
            tokens
        };
        for token in tokens {
            self.common.event_loop_handle.remove(token);
        }
    }

    pub(crate) fn resume_touchpad_physics(&mut self) {
        let entries: Vec<(String, PathBuf)> = {
            let mgr = &mut self.backend.kms().touchpad_physics;
            // Keep claimed libinput devices muted across libinput.resume().
            for dev in mgr.devices.values_mut() {
                let _ = dev
                    .libinput_device
                    .config_send_events_set_mode(SendEventsMode::DISABLED);
            }
            mgr.devices
                .iter()
                .map(|(k, v)| (k.clone(), v.devnode.clone()))
                .collect()
        };

        for (sysname, devnode) in entries {
            let session = self.backend.kms().session.clone();
            let session_fd = match SessionFd::open(session, &devnode) {
                Ok(fd) => fd,
                Err(err) => {
                    warn!(?err, path = %devnode.display(), "Failed to reopen touchpad on resume");
                    continue;
                }
            };
            let dup_fd = {
                let now_ns = monotonic_now_ns();
                let mgr = &mut self.backend.kms().touchpad_physics;
                let Some(dev) = mgr.devices.get_mut(&sysname) else {
                    continue;
                };
                if let Err((err, _session_fd)) = dev.runtime.resume(session_fd) {
                    warn!(
                        error = %err,
                        path = %devnode.display(),
                        "Failed to resume libtouchpadphysics-linux device; skipping touchpad"
                    );
                    continue;
                }
                flush_device_logs(
                    &sysname,
                    dev,
                    &mgr.log_filter,
                    mgr.trace.recorder_mut(),
                    now_ns,
                );
                dev.runtime.as_fd().try_clone_to_owned().ok()
            };
            let token = dup_fd.and_then(|fd| self.register_tpp_device_source(sysname.clone(), fd));
            if let Some(dev) = self.backend.kms().touchpad_physics.devices.get_mut(&sysname) {
                dev.reactor_token = token;
            }
        }
    }

    pub(crate) fn update_touchpad_physics_config(&mut self) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        let updates: Vec<(String, TppConfig, bool)> = {
            let mgr = &self.backend.kms().touchpad_physics;
            mgr.devices
                .iter()
                .map(|(sysname, state)| {
                    let has_external_mouse =
                        mgr.has_external_mouse_for(&state.libinput_device.device_group());
                    let (cfg, disabled) = device_config_for_libinput(
                        &self.common.config,
                        &state.libinput_device,
                        has_external_mouse,
                    );
                    (sysname.clone(), cfg, disabled)
                })
                .collect()
        };

        let now_ns = monotonic_now_ns();
        let mut dispatches: Vec<(TppDevice, bool, EventBatch)> = Vec::new();
        {
            let mgr = &mut self.backend.kms().touchpad_physics;
            let live_flags = mgr.last_physics_flags;
            for (sysname, cfg, disabled) in updates {
                if let Some(dev) = mgr.devices.get_mut(&sysname) {
                    if let Some(batch) = dev.runtime.set_config(cfg) {
                        dev.last_config = cfg;
                        if let Some(trace) = mgr.trace.recorder_mut() {
                            trace.record_tpp_events(now_ns, &sysname, &batch);
                        }
                        if !batch.is_empty() {
                            dispatches.push((
                                dev.device.clone(),
                                dev.last_config.natural_scroll,
                                batch,
                            ));
                        }
                    } else {
                        warn!(
                            device = %sysname,
                            "Rejected invalid touchpadphysics config update; keeping previous config"
                        );
                    }
                    let want_enabled = !disabled;
                    if want_enabled != dev.runtime.is_enabled() {
                        let reset_batch = dev.runtime.set_enabled(want_enabled);
                        if want_enabled {
                            let _ = dev.runtime.set_physics_flags(live_flags);
                        }
                        if let Some(trace) = mgr.trace.recorder_mut() {
                            trace.record_tpp_events(now_ns, &sysname, &reset_batch);
                        }
                        if !reset_batch.is_empty() {
                            dispatches.push((
                                dev.device.clone(),
                                dev.last_config.natural_scroll,
                                reset_batch,
                            ));
                        }
                    }
                    flush_device_logs(
                        &sysname,
                        dev,
                        &mgr.log_filter,
                        mgr.trace.recorder_mut(),
                        now_ns,
                    );
                }
            }
            if !mgr.any_needs_tick() {
                mgr.tracked_pointer_focus.clear();
            }
        }

        let mut dispatched = false;
        for (device, natural_scroll, batch) in dispatches {
            dispatched |= self.dispatch_tpp_events(&device, natural_scroll, now_ns, batch);
        }
        if dispatched {
            self.schedule_tpp_render();
        }
    }

    fn handle_tpp_device_readable(&mut self, sysname: &str) -> PostAction {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return PostAction::Continue;
        }
        let mut immediate_dispatches: Vec<(TppDevice, bool, u64, EventBatch)> = Vec::new();
        let mut wake_vsync = false;
        let mut saw_fallback = false;
        let mut fatal_err = false;

        {
            let mgr = &mut self.backend.kms().touchpad_physics;
            if let Some(dev) = mgr.devices.get_mut(sysname) {
                loop {
                    let (res, batch) = dev.runtime.dispatch();
                    let event_ns = res.event_time_ns;

                    if let Some(trace) = mgr.trace.recorder_mut() {
                        let stats =
                            trace.record_linux_dispatch(sysname, &mut dev.runtime, &res, &batch);
                        if stats.dropped_assist_raw > 0 {
                            warn!(
                                target: "libtouchpadphysics::assist",
                                device = sysname,
                                dropped = stats.dropped_assist_raw,
                                "Dropped raw heatmap frames due to ring overflow"
                            );
                        }
                        if let Some(geom) = stats.last_heatmap_geom {
                            dev.last_heatmap_geom = Some(geom);
                        }
                    }

                    flush_device_logs(
                        sysname,
                        dev,
                        &mgr.log_filter,
                        mgr.trace.recorder_mut(),
                        event_ns,
                    );

                    wake_vsync |= res.wake_vsync;
                    saw_fallback |= res.from_fallback;

                    if !batch.is_empty() {
                        immediate_dispatches.push((
                            dev.device.clone(),
                            dev.last_config.natural_scroll,
                            event_ns,
                            batch,
                        ));
                    }

                    match res.status {
                        LinuxDispatchStatus::More => continue,
                        LinuxDispatchStatus::Ok => break,
                        LinuxDispatchStatus::DeviceRemoved | LinuxDispatchStatus::IoError => {
                            warn!(
                                status = ?res.status,
                                os_errno = ?res.os_errno,
                                sysname,
                                "touchpadphysics device read error; disabling source"
                            );
                            fatal_err = true;
                            break;
                        }
                    }
                }
            }
        }

        if saw_fallback {
            self.sync_pointer_focus_for_tpp();
        } else if wake_vsync {
            let cur_focus = self.current_pointer_focus_id();
            self.backend
                .kms()
                .touchpad_physics
                .tracked_pointer_focus
                .arm(cur_focus);
        }

        let mut dispatched = false;
        for (device, natural_scroll, t_ns, batch) in immediate_dispatches {
            dispatched |= self.dispatch_tpp_events(&device, natural_scroll, t_ns, batch);
        }
        if dispatched || wake_vsync {
            self.schedule_tpp_render();
        }
        self.sync_tracked_focus_idle();

        if fatal_err {
            PostAction::Disable
        } else {
            PostAction::Continue
        }
    }

    pub(crate) fn tick_touchpad_physics_for_output(
        &mut self,
        output: &Output,
        sequence: usize,
        present_time: Time<Monotonic>,
    ) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        if !self.backend.kms().touchpad_physics.any_needs_tick() {
            return;
        }
        if self.active_pointer_output().as_ref() != Some(output) {
            return;
        }
        // SurfaceThreadState sends SendFrames twice with the same sequence (after redraw
        // submission and again on VBlank). Deduplicate by (output, sequence) so we tick once per VSync.
        if !self
            .backend
            .kms()
            .touchpad_physics
            .should_tick_sequence(&output.name(), sequence)
        {
            return;
        }

        let present_ns = time_to_ns(present_time);
        let now_ns = monotonic_now_ns();
        let refresh_period_ns = active_output_refresh_duration(self).as_nanos() as u64;

        // If the pointer focus surface changed or unmapped since last tick, cancel momentum first.
        self.sync_pointer_focus_for_tpp();

        let mut dispatches: Vec<(TppDevice, bool, EventBatch)> = Vec::new();
        let mut keep_rendering = false;

        {
            let mgr = &mut self.backend.kms().touchpad_physics;
            if let Some(trace) = mgr.trace.recorder_mut() {
                trace.record_vsync_tick(present_ns, now_ns);
            }
            for (sysname, dev) in mgr.devices.iter_mut() {
                if dev.last_refresh_period_ns != refresh_period_ns
                    && dev.runtime.set_refresh_period(refresh_period_ns)
                {
                    dev.last_refresh_period_ns = refresh_period_ns;
                }
                if !dev.runtime.is_enabled() || !dev.runtime.need_vsync_tick() {
                    continue;
                }
                let batch = dev.runtime.tick_vsync(present_ns, now_ns);
                if let Some(trace) = mgr.trace.recorder_mut() {
                    trace.record_tpp_events(now_ns, sysname, &batch);
                }
                if batch.need_vsync_tick {
                    keep_rendering = true;
                }
                if !batch.is_empty() {
                    dispatches.push((dev.device.clone(), dev.last_config.natural_scroll, batch));
                }
                flush_device_logs(
                    sysname,
                    dev,
                    &mgr.log_filter,
                    mgr.trace.recorder_mut(),
                    now_ns,
                );
            }
            if !mgr.any_needs_tick() {
                mgr.tracked_pointer_focus.clear();
            }
        }

        let mut dispatched = false;
        for (device, natural_scroll, batch) in dispatches {
            dispatched |= self.dispatch_tpp_events(&device, natural_scroll, now_ns, batch);
        }
        if dispatched || keep_rendering {
            self.schedule_tpp_render();
        }
        self.sync_tracked_focus_idle();
    }

    pub(crate) fn notify_touchpad_physics_typing(&mut self) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        if self.backend.kms().touchpad_physics.devices.is_empty() {
            return;
        }

        let now_ns = monotonic_now_ns();
        let mgr = &mut self.backend.kms().touchpad_physics;
        if let Some(trace) = mgr.trace.recorder_mut() {
            trace.record_typing(now_ns);
        }
        for dev in mgr.devices.values_mut() {
            if !dev.runtime.is_enabled() {
                continue;
            }
            dev.runtime.notify_typing(now_ns);
        }
    }

    /// Mutates every enabled touchpad runtime synchronously, then defers Wayland event
    /// dispatch via `calloop::insert_idle` so callers running under Seat / KeyboardInner
    /// locks (such as `SeatHandler::focus_changed`) never re-enter `process_input_event`.
    fn run_touchpad_physics_deferred(
        &mut self,
        record_trigger: impl FnOnce(&mut TraceRecorder, u64),
        mut f: impl FnMut(&mut LinuxDevice<SessionFd>) -> EventBatch,
    ) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        if self.backend.kms().touchpad_physics.devices.is_empty() {
            return;
        }

        let now_ns = monotonic_now_ns();
        let mut dispatches: Vec<(TppDevice, bool, EventBatch)> = Vec::new();
        {
            let mgr = &mut self.backend.kms().touchpad_physics;
            if let Some(trace) = mgr.trace.recorder_mut() {
                record_trigger(trace, now_ns);
            }
            for (sysname, dev) in mgr.devices.iter_mut() {
                if !dev.runtime.is_enabled() {
                    continue;
                }
                let batch = f(&mut dev.runtime);
                if let Some(trace) = mgr.trace.recorder_mut() {
                    trace.record_tpp_events(now_ns, sysname, &batch);
                }
                if !batch.is_empty() {
                    dispatches.push((dev.device.clone(), dev.last_config.natural_scroll, batch));
                }
                flush_device_logs(
                    sysname,
                    dev,
                    &mgr.log_filter,
                    mgr.trace.recorder_mut(),
                    now_ns,
                );
            }
            if !mgr.any_needs_tick() {
                mgr.tracked_pointer_focus.clear();
            }
        }

        if !dispatches.is_empty() {
            self.common.event_loop_handle.insert_idle(move |state| {
                let mut dispatched = false;
                for (device, natural_scroll, batch) in dispatches {
                    dispatched |= state.dispatch_tpp_events(&device, natural_scroll, now_ns, batch);
                }
                if dispatched {
                    state.schedule_tpp_render();
                }
            });
        }
    }

    pub(crate) fn update_touchpad_physics_flags(&mut self, modifiers: ModifiersState) {
        if !matches!(self.backend, BackendData::Kms(_)) {
            return;
        }
        let flags = tpp_physics_flags_from_smithay(modifiers);
        let mgr = &mut self.backend.kms().touchpad_physics;
        if flags == mgr.last_physics_flags {
            return;
        }
        mgr.last_physics_flags = flags;
        self.run_touchpad_physics_deferred(
            |trace, now_ns| trace.record_physics_flags(now_ns, flags.bits()),
            |runtime| runtime.set_physics_flags(flags),
        );
    }

    pub(crate) fn notify_touchpad_physics_focus_changed(&mut self) {
        self.run_touchpad_physics_deferred(
            |trace, now_ns| trace.record_focus_changed(now_ns),
            |runtime| runtime.notify_focus_changed(),
        );
    }

    fn dispatch_tpp_events(
        &mut self,
        device: &TppDevice,
        natural_scroll: bool,
        t_ns: u64,
        batch: EventBatch,
    ) -> bool {
        if batch.is_empty() {
            return false;
        }

        for event in translate_tpp_events(device, natural_scroll, t_ns, batch.as_slice()) {
            self.process_input_event(event, InputBackendId::Normal);
        }
        true
    }
}

fn translate_tpp_events(
    device: &TppDevice,
    natural_scroll: bool,
    t_ns: u64,
    events: &[TppEvent],
) -> Vec<InputEvent<TppBackend>> {
    let time = input_time_from_ns(t_ns);
    let mut out = Vec::with_capacity(events.len());

    for &ev in events {
        match ev {
            TppEvent::PointerMotion { dx, dy } => {
                out.push(InputEvent::<TppBackend>::PointerMotion {
                    event: TppPointerMotionEvent {
                        device: device.clone(),
                        time,
                        dx,
                        dy,
                    },
                });
            }
            TppEvent::Button { code, pressed } => {
                out.push(InputEvent::<TppBackend>::PointerButton {
                    event: TppPointerButtonEvent {
                        device: device.clone(),
                        time,
                        button_code: code,
                        state: if pressed {
                            ButtonState::Pressed
                        } else {
                            ButtonState::Released
                        },
                    },
                });
            }
            TppEvent::Scroll { dx, dy, .. } => {
                let horizontal = (dx != 0.0).then_some(dx);
                let vertical = (dy != 0.0).then_some(dy);
                if horizontal.is_some() || vertical.is_some() {
                    out.push(InputEvent::<TppBackend>::PointerAxis {
                        event: TppPointerAxisEvent {
                            device: device.clone(),
                            time,
                            horizontal,
                            vertical,
                            natural_scroll,
                        },
                    });
                }
            }
            TppEvent::ScrollStop {
                horizontal,
                vertical,
                suppress_client_fling,
                ..
            } => {
                // Emit per-axis stop separately so a non-zero final delta never overwrites axis_stop.
                out.push(InputEvent::<TppBackend>::PointerAxis {
                    event: TppPointerAxisEvent {
                        device: device.clone(),
                        time,
                        horizontal: horizontal.then_some(0.0),
                        vertical: vertical.then_some(0.0),
                        natural_scroll,
                    },
                });
                if suppress_client_fling {
                    out.push(InputEvent::<TppBackend>::GestureHoldBegin {
                        event: TppGestureHoldBeginEvent {
                            device: device.clone(),
                            time,
                            fingers: 2,
                        },
                    });
                    out.push(InputEvent::<TppBackend>::GestureHoldEnd {
                        event: TppGestureHoldEndEvent {
                            device: device.clone(),
                            time,
                            cancelled: true,
                        },
                    });
                }
            }
            TppEvent::GestureSwipeBegin { fingers } => {
                out.push(InputEvent::<TppBackend>::GestureSwipeBegin {
                    event: TppGestureSwipeBeginEvent {
                        device: device.clone(),
                        time,
                        fingers: fingers.max(0) as u32,
                    },
                });
            }
            TppEvent::GestureSwipeUpdate { dx_mm, dy_mm, .. } => {
                out.push(InputEvent::<TppBackend>::GestureSwipeUpdate {
                    event: TppGestureSwipeUpdateEvent {
                        device: device.clone(),
                        time,
                        dx: dx_mm * GESTURE_PX_PER_MM,
                        dy: dy_mm * GESTURE_PX_PER_MM,
                    },
                });
            }
            TppEvent::GestureSwipeEnd { cancelled, .. } => {
                out.push(InputEvent::<TppBackend>::GestureSwipeEnd {
                    event: TppGestureSwipeEndEvent {
                        device: device.clone(),
                        time,
                        cancelled,
                    },
                });
            }
            TppEvent::GesturePinchBegin { fingers } => {
                out.push(InputEvent::<TppBackend>::GesturePinchBegin {
                    event: TppGesturePinchBeginEvent {
                        device: device.clone(),
                        time,
                        fingers: fingers.max(0) as u32,
                    },
                });
            }
            TppEvent::GesturePinchUpdate {
                dx_mm,
                dy_mm,
                scale,
                rotation_deg,
                ..
            } => {
                out.push(InputEvent::<TppBackend>::GesturePinchUpdate {
                    event: TppGesturePinchUpdateEvent {
                        device: device.clone(),
                        time,
                        dx: dx_mm * GESTURE_PX_PER_MM,
                        dy: dy_mm * GESTURE_PX_PER_MM,
                        scale,
                        rotation: rotation_deg,
                    },
                });
            }
            TppEvent::GesturePinchEnd { cancelled, .. } => {
                out.push(InputEvent::<TppBackend>::GesturePinchEnd {
                    event: TppGesturePinchEndEvent {
                        device: device.clone(),
                        time,
                        cancelled,
                    },
                });
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cosmic_comp_config::input::{AccelConfig, ScrollConfig, TapConfig};
    use touchpadphysics_linux::{Phase, ScrollStopReason};

    fn test_device() -> TppDevice {
        TppDevice {
            id: "tpp:event0".to_string(),
            name: "Test Touchpad".to_string(),
            usb_id: None,
            syspath: None,
        }
    }

    #[test]
    fn translate_scroll_stop_and_gesture_scaling() {
        let dev = test_device();
        let t_ns = 123_456_789;
        let expected_usec = t_ns / 1_000;

        let scroll_events = translate_tpp_events(
            &dev,
            true,
            t_ns,
            &[
                TppEvent::Scroll {
                    dx: 0.0,
                    dy: 4.5,
                    scroll_phase: Phase::Changed,
                    momentum_phase: Phase::None,
                },
                TppEvent::ScrollStop {
                    reason: ScrollStopReason::TouchCaught,
                    horizontal: false,
                    vertical: true,
                    suppress_client_fling: true,
                },
            ],
        );
        assert_eq!(scroll_events.len(), 4);

        match &scroll_events[0] {
            InputEvent::PointerAxis { event } => {
                assert_eq!(event.amount(Axis::Horizontal), None);
                assert_eq!(event.amount(Axis::Vertical), Some(4.5));
                assert_eq!(event.source(), AxisSource::Finger);
                assert_eq!(
                    event.relative_direction(Axis::Vertical),
                    AxisRelativeDirection::Inverted
                );
                assert_eq!(event.time(), InputTime::from_micros(expected_usec));
            }
            other => panic!("expected PointerAxis delta, got {other:?}"),
        }

        match &scroll_events[1] {
            InputEvent::PointerAxis { event } => {
                assert_eq!(event.amount(Axis::Horizontal), None);
                assert_eq!(event.amount(Axis::Vertical), Some(0.0));
                assert_eq!(event.source(), AxisSource::Finger);
                assert_eq!(
                    event.relative_direction(Axis::Vertical),
                    AxisRelativeDirection::Inverted
                );
                assert_eq!(event.time(), InputTime::from_micros(expected_usec));
            }
            other => panic!("expected PointerAxis stop, got {other:?}"),
        }

        match &scroll_events[2] {
            InputEvent::GestureHoldBegin { event } => {
                assert_eq!(event.fingers(), 2);
                assert_eq!(event.time(), InputTime::from_micros(expected_usec));
            }
            other => panic!("expected GestureHoldBegin, got {other:?}"),
        }

        match &scroll_events[3] {
            InputEvent::GestureHoldEnd { event } => {
                assert!(event.cancelled());
                assert_eq!(event.time(), InputTime::from_micros(expected_usec));
            }
            other => panic!("expected GestureHoldEnd, got {other:?}"),
        }

        // Cancelled stop with suppress_client_fling emits axis_stop + cancelled 2-finger hold.
        let cancelled_stop = translate_tpp_events(
            &dev,
            true,
            t_ns,
            &[TppEvent::ScrollStop {
                reason: ScrollStopReason::Cancelled,
                horizontal: true,
                vertical: true,
                suppress_client_fling: true,
            }],
        );
        assert_eq!(cancelled_stop.len(), 3);
        assert!(matches!(cancelled_stop[0], InputEvent::PointerAxis { .. }));
        assert!(matches!(cancelled_stop[1], InputEvent::GestureHoldBegin { .. }));
        assert!(matches!(
            &cancelled_stop[2],
            InputEvent::GestureHoldEnd { event } if event.cancelled()
        ));

        // Natural momentum-decay stop (suppress_client_fling == false) omits the synthetic hold.
        let natural_momentum_end = translate_tpp_events(
            &dev,
            true,
            t_ns,
            &[
                TppEvent::Scroll {
                    dx: 0.0,
                    dy: 0.13,
                    scroll_phase: Phase::None,
                    momentum_phase: Phase::Ended,
                },
                TppEvent::ScrollStop {
                    reason: ScrollStopReason::Natural,
                    horizontal: true,
                    vertical: true,
                    suppress_client_fling: false,
                },
            ],
        );
        assert_eq!(natural_momentum_end.len(), 2);
        match &natural_momentum_end[0] {
            InputEvent::PointerAxis { event } => {
                assert_eq!(event.amount(Axis::Horizontal), None);
                assert_eq!(event.amount(Axis::Vertical), Some(0.13));
            }
            other => panic!("expected PointerAxis delta, got {other:?}"),
        }
        match &natural_momentum_end[1] {
            InputEvent::PointerAxis { event } => {
                assert_eq!(event.amount(Axis::Horizontal), Some(0.0));
                assert_eq!(event.amount(Axis::Vertical), Some(0.0));
            }
            other => panic!("expected PointerAxis stop, got {other:?}"),
        }

        // Active-lift Natural stop (suppress_client_fling == true) keeps the cancelled GestureHold.
        let active_lift_natural = translate_tpp_events(
            &dev,
            true,
            t_ns,
            &[
                TppEvent::Scroll {
                    dx: 0.0,
                    dy: 2.5,
                    scroll_phase: Phase::Ended,
                    momentum_phase: Phase::None,
                },
                TppEvent::ScrollStop {
                    reason: ScrollStopReason::Natural,
                    horizontal: false,
                    vertical: true,
                    suppress_client_fling: true,
                },
            ],
        );
        assert_eq!(active_lift_natural.len(), 4);
        assert!(matches!(
            active_lift_natural[2],
            InputEvent::GestureHoldBegin { .. }
        ));
        assert!(matches!(
            &active_lift_natural[3],
            InputEvent::GestureHoldEnd { event } if event.cancelled()
        ));

        // Non-natural scroll maps to Identical, and zero-delta scroll emits nothing.
        let non_natural = translate_tpp_events(
            &dev,
            false,
            t_ns,
            &[
                TppEvent::Scroll {
                    dx: 0.0,
                    dy: 0.0,
                    scroll_phase: Phase::Changed,
                    momentum_phase: Phase::None,
                },
                TppEvent::Scroll {
                    dx: -2.0,
                    dy: 0.0,
                    scroll_phase: Phase::Changed,
                    momentum_phase: Phase::None,
                },
            ],
        );
        assert_eq!(non_natural.len(), 1);
        match &non_natural[0] {
            InputEvent::PointerAxis { event } => {
                assert_eq!(event.amount(Axis::Horizontal), Some(-2.0));
                assert_eq!(event.amount(Axis::Vertical), None);
                assert_eq!(
                    event.relative_direction(Axis::Horizontal),
                    AxisRelativeDirection::Identical
                );
            }
            other => panic!("expected PointerAxis, got {other:?}"),
        }

        let button_and_gesture = translate_tpp_events(
            &dev,
            true,
            t_ns,
            &[
                TppEvent::Button {
                    code: touchpadphysics_linux::BTN_LEFT,
                    pressed: true,
                },
                TppEvent::Button {
                    code: touchpadphysics_linux::BTN_LEFT,
                    pressed: false,
                },
                TppEvent::GestureSwipeBegin { fingers: -2 },
                TppEvent::GestureSwipeBegin { fingers: 3 },
                TppEvent::GestureSwipeUpdate {
                    dx_mm: 1.5,
                    dy_mm: -2.25,
                    fingers: 3,
                },
                TppEvent::GestureSwipeEnd {
                    fingers: 3,
                    cancelled: true,
                },
                TppEvent::GesturePinchBegin { fingers: -1 },
                TppEvent::GesturePinchBegin { fingers: 2 },
                TppEvent::GesturePinchUpdate {
                    dx_mm: 0.5,
                    dy_mm: -1.25,
                    scale: 1.75,
                    rotation_deg: 18.5,
                    fingers: 2,
                },
                TppEvent::GesturePinchEnd {
                    fingers: 2,
                    cancelled: false,
                },
            ],
        );
        assert_eq!(button_and_gesture.len(), 10);

        match &button_and_gesture[0] {
            InputEvent::PointerButton { event } => {
                assert_eq!(event.button_code(), touchpadphysics_linux::BTN_LEFT);
                assert_eq!(event.state(), ButtonState::Pressed);
            }
            other => panic!("expected PointerButton pressed, got {other:?}"),
        }
        match &button_and_gesture[1] {
            InputEvent::PointerButton { event } => {
                assert_eq!(event.button_code(), touchpadphysics_linux::BTN_LEFT);
                assert_eq!(event.state(), ButtonState::Released);
            }
            other => panic!("expected PointerButton released, got {other:?}"),
        }
        match &button_and_gesture[2] {
            InputEvent::GestureSwipeBegin { event } => {
                assert_eq!(event.fingers(), 0);
            }
            other => panic!("expected GestureSwipeBegin clamped, got {other:?}"),
        }
        match &button_and_gesture[3] {
            InputEvent::GestureSwipeBegin { event } => {
                assert_eq!(event.fingers(), 3);
            }
            other => panic!("expected GestureSwipeBegin, got {other:?}"),
        }
        match &button_and_gesture[4] {
            InputEvent::GestureSwipeUpdate { event } => {
                assert_eq!(event.delta_x(), 15.0);
                assert_eq!(event.delta_y(), -22.5);
            }
            other => panic!("expected GestureSwipeUpdate, got {other:?}"),
        }
        match &button_and_gesture[5] {
            InputEvent::GestureSwipeEnd { event } => {
                assert!(event.cancelled());
            }
            other => panic!("expected GestureSwipeEnd, got {other:?}"),
        }
        match &button_and_gesture[6] {
            InputEvent::GesturePinchBegin { event } => {
                assert_eq!(event.fingers(), 0);
            }
            other => panic!("expected GesturePinchBegin clamped, got {other:?}"),
        }
        match &button_and_gesture[7] {
            InputEvent::GesturePinchBegin { event } => {
                assert_eq!(event.fingers(), 2);
            }
            other => panic!("expected GesturePinchBegin, got {other:?}"),
        }
        match &button_and_gesture[8] {
            InputEvent::GesturePinchUpdate { event } => {
                assert_eq!(event.delta_x(), 5.0);
                assert_eq!(event.delta_y(), -12.5);
                assert_eq!(event.scale(), 1.75);
                assert_eq!(event.rotation(), 18.5);
            }
            other => panic!("expected GesturePinchUpdate, got {other:?}"),
        }
        match &button_and_gesture[9] {
            InputEvent::GesturePinchEnd { event } => {
                assert!(!event.cancelled());
            }
            other => panic!("expected GesturePinchEnd, got {other:?}"),
        }
    }

    #[test]
    fn vsync_sequence_dedup() {
        let mut mgr = TppManager::default();
        assert!(mgr.should_tick_sequence("eDP-1", 42));
        assert!(!mgr.should_tick_sequence("eDP-1", 42));
        assert!(mgr.should_tick_sequence("DP-1", 42));
        assert!(!mgr.should_tick_sequence("DP-1", 42));
        assert!(mgr.should_tick_sequence("eDP-1", 43));
        assert!(!mgr.should_tick_sequence("eDP-1", 43));
    }

    #[test]
    fn tracked_pointer_focus_lifecycle() {
        let mut tracked: TrackedPointerFocus<u32> = TrackedPointerFocus::Idle;

        // First sync while Idle arms without falsely signalling a focus change.
        assert!(!tracked.sync(Some(1)));
        assert_eq!(tracked, TrackedPointerFocus::Active(Some(1)));
        assert!(!tracked.sync(Some(1)));

        // Switching windows after clearing to Idle does not kill frame 1 of the next glide.
        tracked.clear();
        tracked.arm(Some(2));
        assert!(!tracked.sync(Some(2)));

        // Moving onto another window mid-glide cancels momentum.
        assert!(tracked.sync(Some(3)));
        assert_eq!(tracked, TrackedPointerFocus::Active(Some(3)));
        assert!(!tracked.sync(Some(3)));

        // Starting a glide over empty background (None) and moving onto a window cancels.
        tracked.clear();
        tracked.arm(None);
        assert!(!tracked.sync(None));
        assert!(tracked.sync(Some(4)));
        assert!(tracked.sync(None));
    }

    #[test]
    fn config_and_modifier_mapping() {
        let defaults = TppConfig::default();

        // Pointer speed clamps to [0.4, 2.0].
        let low = InputConfig {
            acceleration: Some(AccelConfig {
                profile: None,
                speed: -10.0,
            }),
            ..InputConfig::default()
        };
        let (cfg_low, disabled_low) = tpp_config_from_cosmic(None, &low, false);
        assert!(cfg_low.is_valid());
        assert_eq!(cfg_low.pointer_scale, 0.4);
        assert_eq!(cfg_low.accel_profile, TppAccelProfile::Adaptive);
        assert!(!disabled_low);

        let high = InputConfig {
            acceleration: Some(AccelConfig {
                profile: Some(AccelProfile::Flat),
                speed: 10.0,
            }),
            ..InputConfig::default()
        };
        let (cfg_high, _) = tpp_config_from_cosmic(None, &high, false);
        assert!(cfg_high.is_valid());
        assert_eq!(cfg_high.pointer_scale, 2.0);
        assert_eq!(cfg_high.accel_profile, TppAccelProfile::Flat);

        // Non-finite accel.speed must not poison TppConfig.
        for bad_speed in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad_accel = InputConfig {
                acceleration: Some(AccelConfig {
                    profile: None,
                    speed: bad_speed,
                }),
                ..InputConfig::default()
            };
            let (cfg, _) = tpp_config_from_cosmic(None, &bad_accel, false);
            assert!(cfg.is_valid());
            assert_eq!(cfg.pointer_scale, defaults.pointer_scale);
        }

        // Invalid or non-positive scroll_factor values are ignored.
        for bad_factor in [0.0, -1.5, f64::NAN, f64::INFINITY] {
            let bad_scroll = InputConfig {
                scroll_config: Some(ScrollConfig {
                    scroll_factor: Some(bad_factor),
                    ..ScrollConfig::default()
                }),
                ..InputConfig::default()
            };
            let (cfg, _) = tpp_config_from_cosmic(None, &bad_scroll, false);
            assert!(cfg.is_valid());
            assert_eq!(cfg.scroll_scale, defaults.scroll_scale);
        }

        // tap_drag and tap_drag_lock require tap.enabled and tap.drag.
        let tap_disabled_with_drag = InputConfig {
            tap_config: Some(TapConfig {
                enabled: false,
                button_map: Some(TapButtonMap::LeftMiddleRight),
                drag: true,
                drag_lock: true,
            }),
            ..InputConfig::default()
        };
        let (cfg_tap_off, _) = tpp_config_from_cosmic(None, &tap_disabled_with_drag, false);
        assert!(!cfg_tap_off.tap_to_click);
        assert!(!cfg_tap_off.tap_drag);
        assert_eq!(cfg_tap_off.tap_drag_lock, TppDragLock::None);
        assert_eq!(cfg_tap_off.tap_button_map, TppTapButtonMap::LeftMiddleRight);

        let tap_no_drag_with_lock = InputConfig {
            tap_config: Some(TapConfig {
                enabled: true,
                button_map: None,
                drag: false,
                drag_lock: true,
            }),
            ..InputConfig::default()
        };
        let (cfg_no_drag, _) = tpp_config_from_cosmic(None, &tap_no_drag_with_lock, false);
        assert!(cfg_no_drag.tap_to_click);
        assert!(!cfg_no_drag.tap_drag);
        assert_eq!(cfg_no_drag.tap_drag_lock, TppDragLock::None);

        // device_config overrides default_config and maps all Phase 1-3 tpp_config_t fields.
        let default_cfg = InputConfig {
            state: DeviceState::Enabled,
            acceleration: Some(AccelConfig {
                profile: Some(AccelProfile::Adaptive),
                speed: 0.0,
            }),
            click_method: Some(ClickMethod::Clickfinger),
            disable_while_typing: Some(true),
            left_handed: Some(false),
            middle_button_emulation: Some(false),
            scroll_config: Some(ScrollConfig {
                method: Some(ScrollMethod::TwoFinger),
                natural_scroll: Some(true),
                scroll_factor: Some(1.25),
                ..ScrollConfig::default()
            }),
            tap_config: Some(TapConfig {
                enabled: false,
                button_map: Some(TapButtonMap::LeftRightMiddle),
                drag: false,
                drag_lock: false,
            }),
            ..InputConfig::default()
        };
        let device_cfg = InputConfig {
            state: DeviceState::Disabled,
            acceleration: Some(AccelConfig {
                profile: Some(AccelProfile::Flat),
                speed: 0.5,
            }),
            click_method: Some(ClickMethod::ButtonAreas),
            disable_while_typing: Some(false),
            left_handed: Some(true),
            middle_button_emulation: Some(true),
            scroll_config: Some(ScrollConfig {
                method: Some(ScrollMethod::Edge),
                natural_scroll: Some(false),
                scroll_factor: Some(1.75),
                ..ScrollConfig::default()
            }),
            tap_config: Some(TapConfig {
                enabled: true,
                button_map: Some(TapButtonMap::LeftMiddleRight),
                drag: true,
                drag_lock: true,
            }),
            ..InputConfig::default()
        };
        let (cfg_override, disabled) =
            tpp_config_from_cosmic(Some(&device_cfg), &default_cfg, false);
        assert!(cfg_override.is_valid());
        assert!(disabled);
        assert_eq!(cfg_override.accel_profile, TppAccelProfile::Flat);
        assert_eq!(cfg_override.click_method, TppClickMethod::ButtonAreas);
        assert!(!cfg_override.disable_while_typing);
        assert!(cfg_override.left_handed);
        assert!(cfg_override.middle_button_emulation);
        assert_eq!(cfg_override.scroll_method, TppScrollMethod::Edge);
        assert!(!cfg_override.natural_scroll);
        assert_eq!(cfg_override.scroll_scale, 1.75);
        assert!(cfg_override.tap_to_click);
        assert!(cfg_override.tap_drag);
        assert_eq!(cfg_override.tap_drag_lock, TppDragLock::Timeout);
        assert_eq!(cfg_override.tap_button_map, TppTapButtonMap::LeftMiddleRight);

        // ScrollMethod::NoScroll disables scrolling; OnButtonDown keeps default TwoFinger.
        let no_scroll = InputConfig {
            scroll_config: Some(ScrollConfig {
                method: Some(ScrollMethod::NoScroll),
                ..ScrollConfig::default()
            }),
            ..InputConfig::default()
        };
        let (cfg_no_scroll, _) = tpp_config_from_cosmic(None, &no_scroll, false);
        assert_eq!(cfg_no_scroll.scroll_method, TppScrollMethod::None);

        let on_btn_scroll = InputConfig {
            scroll_config: Some(ScrollConfig {
                method: Some(ScrollMethod::OnButtonDown),
                ..ScrollConfig::default()
            }),
            ..InputConfig::default()
        };
        let (cfg_on_btn, _) = tpp_config_from_cosmic(None, &on_btn_scroll, false);
        assert_eq!(cfg_on_btn.scroll_method, TppScrollMethod::TwoFinger);

        // DeviceState::DisabledOnExternalMouse toggles disabled from external mouse presence.
        let disable_on_mouse = InputConfig {
            state: DeviceState::DisabledOnExternalMouse,
            ..InputConfig::default()
        };
        let (_, disabled_without_mouse) = tpp_config_from_cosmic(None, &disable_on_mouse, false);
        let (_, disabled_with_mouse) = tpp_config_from_cosmic(None, &disable_on_mouse, true);
        assert!(!disabled_without_mouse);
        assert!(disabled_with_mouse);

        // Modifier translation maps Ctrl/Alt/Super to MOMENTUM_BRAKE and excludes Shift.
        assert_eq!(
            tpp_physics_flags_from_smithay(ModifiersState::default()),
            TppPhysicsFlags::NONE
        );
        let mut shift_only = ModifiersState::default();
        shift_only.shift = true;
        assert_eq!(
            tpp_physics_flags_from_smithay(shift_only),
            TppPhysicsFlags::NONE
        );
        let mut ctrl_only = ModifiersState::default();
        ctrl_only.ctrl = true;
        assert_eq!(
            tpp_physics_flags_from_smithay(ctrl_only),
            TppPhysicsFlags::MOMENTUM_BRAKE
        );
        let mut alt_only = ModifiersState::default();
        alt_only.alt = true;
        assert_eq!(
            tpp_physics_flags_from_smithay(alt_only),
            TppPhysicsFlags::MOMENTUM_BRAKE
        );
        let mut logo_only = ModifiersState::default();
        logo_only.logo = true;
        assert_eq!(
            tpp_physics_flags_from_smithay(logo_only),
            TppPhysicsFlags::MOMENTUM_BRAKE
        );
        let mut all_mods = ModifiersState::default();
        all_mods.ctrl = true;
        all_mods.alt = true;
        all_mods.logo = true;
        all_mods.shift = true;
        assert_eq!(
            tpp_physics_flags_from_smithay(all_mods),
            TppPhysicsFlags::MOMENTUM_BRAKE
        );
    }
}
