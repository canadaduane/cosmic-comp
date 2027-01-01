// SPDX-License-Identifier: GPL-3.0-only
//! Structured diagnostic log emission to `tracing`/`journald`, atomic `.jsonl` trace file
//! publishing, and private `$XDG_RUNTIME_DIR` trigger socket for `libtouchpadphysics`.

use std::{
    fs::{self, OpenOptions, Permissions},
    io::{self, BufWriter, ErrorKind, Read, Write},
    os::{
        fd::{AsFd, BorrowedFd},
        unix::{
            fs::{OpenOptionsExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
};

use touchpadphysics_linux::{LogBatch, LogFilter, LogLevel, LogRecord, LogSubsystem};
use touchpadphysics_trace::{
    DEFAULT_MAX_BYTES, TraceDeviceMeta, TraceRecorder, parse_window_secs, sanitize_note,
};
use tracing::{info, warn};

const DUMP_RATE_LIMIT_NS: u64 = 2_000_000_000;
const MAX_SOCKET_CMD_BYTES: usize = 256;
const MAX_ACCEPTS_PER_WAKEUP: usize = 8;

/// Parses `COSMIC_TOUCHPAD_LOG` into a per-subsystem [`LogFilter`] (defaults to `Warn`).
pub fn log_filter_from_env() -> LogFilter {
    LogFilter::parse(std::env::var("COSMIC_TOUCHPAD_LOG").ok().as_deref())
}

macro_rules! emit_for_target {
    ($target:literal, $rec:expr, $sysname:expr) => {
        match $rec.level {
            LogLevel::Error => tracing::error!(
                target: $target,
                device = $sysname,
                t_ns = $rec.t_ns,
                level = %$rec.level,
                "{}",
                $rec
            ),
            LogLevel::Warn => tracing::warn!(
                target: $target,
                device = $sysname,
                t_ns = $rec.t_ns,
                level = %$rec.level,
                "{}",
                $rec
            ),
            LogLevel::Info | LogLevel::Debug | LogLevel::Trace => tracing::info!(
                target: $target,
                device = $sysname,
                t_ns = $rec.t_ns,
                level = %$rec.level,
                "{}",
                $rec
            ),
            LogLevel::Off => {}
        }
    };
}

fn emit_log_record(sysname: &str, rec: &LogRecord) {
    match rec.subsystem {
        LogSubsystem::Engine => emit_for_target!("libtouchpadphysics::engine", rec, sysname),
        LogSubsystem::Contacts => emit_for_target!("libtouchpadphysics::contacts", rec, sysname),
        LogSubsystem::Scroll => emit_for_target!("libtouchpadphysics::scroll", rec, sysname),
        LogSubsystem::Tap => emit_for_target!("libtouchpadphysics::tap", rec, sysname),
        LogSubsystem::Gesture => emit_for_target!("libtouchpadphysics::gesture", rec, sysname),
        LogSubsystem::Assist => emit_for_target!("libtouchpadphysics::assist", rec, sysname),
        _ => emit_for_target!("libtouchpadphysics", rec, sysname),
    }
}

/// Emits a drained `LogBatch` into `tracing` (`systemd-journald`) and appends records to the
/// rolling trace recorder when enabled.
///
/// `Info`/`Debug`/`Trace` records emit via `tracing::info!` with a `level` field so
/// `COSMIC_TOUCHPAD_LOG=debug` works in release builds without relaxing `release_max_level_info`.
pub fn emit_log_batch(
    sysname: &str,
    filter: &LogFilter,
    batch: LogBatch,
    mut trace: Option<&mut TraceRecorder>,
    fallback_t_ns: u64,
) {
    if batch.dropped > 0 {
        tracing::warn!(
            target: "libtouchpadphysics",
            device = sysname,
            dropped = batch.dropped,
            "Dropped touchpadphysics diagnostic log records due to ring overflow"
        );
    }

    for rec in batch.iter() {
        if filter.allows(rec) {
            emit_log_record(sysname, rec);
        }
        if let Some(recorder) = trace.as_deref_mut() {
            recorder.record_log(sysname, rec, fallback_t_ns);
        }
    }
}

fn default_trace_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("COSMIC_TOUCHPAD_TRACE_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join("touchpad-traces");
    }
    PathBuf::from("touchpad-traces")
}

/// Builds a rolling [`TraceRecorder`] paired with a [`TraceFileDumper`] when
/// `COSMIC_TOUCHPAD_TRACE` is enabled.
pub fn trace_recorder_from_env() -> Option<(TraceRecorder, TraceFileDumper)> {
    let window_secs = parse_window_secs(std::env::var("COSMIC_TOUCHPAD_TRACE").ok().as_deref())?;
    let recorder = TraceRecorder::new(window_secs, DEFAULT_MAX_BYTES)?;
    Some((recorder, TraceFileDumper::new(default_trace_dir())))
}

#[derive(Debug)]
pub enum DumpError {
    RateLimited,
    Io(io::Error),
}

/// Imperative filesystem sink that publishes [`TraceRecorder`] snapshots atomically to
/// timestamped `0600` `.jsonl` files with a 2-second rate limit.
pub struct TraceFileDumper {
    output_dir: PathBuf,
    last_dump_t_ns: Option<u64>,
}

impl TraceFileDumper {
    pub fn new(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            last_dump_t_ns: None,
        }
    }

    /// Dumps the buffered trace atomically to a `.jsonl` file, enforcing a 2-second rate limit.
    pub fn try_dump_rate_limited(
        &mut self,
        recorder: &TraceRecorder,
        devices_meta: &[TraceDeviceMeta],
        note: Option<&str>,
        dump_t_ns: u64,
    ) -> Result<PathBuf, DumpError> {
        if let Some(prev) = self.last_dump_t_ns
            && dump_t_ns.saturating_sub(prev) < DUMP_RATE_LIMIT_NS
        {
            return Err(DumpError::RateLimited);
        }
        let path = self
            .dump_to_file(recorder, devices_meta, note, dump_t_ns)
            .map_err(DumpError::Io)?;
        self.last_dump_t_ns = Some(dump_t_ns);
        Ok(path)
    }

    pub fn dump_to_file(
        &self,
        recorder: &TraceRecorder,
        devices_meta: &[TraceDeviceMeta],
        note: Option<&str>,
        dump_t_ns: u64,
    ) -> io::Result<PathBuf> {
        fs::create_dir_all(&self.output_dir)?;

        let now_zoned = jiff::Zoned::now();
        let stamp = now_zoned.strftime("tpp-trace-%Y%m%d-%H%M%S").to_string();
        let ms = now_zoned.timestamp().subsec_millisecond();

        let tmp_path = self.output_dir.join(format!(
            ".tpp-trace-{}-{}.tmp",
            std::process::id(),
            dump_t_ns
        ));

        let write_result = (|| -> io::Result<()> {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            recorder.dump_jsonl(
                devices_meta,
                now_zoned.timestamp().as_millisecond(),
                dump_t_ns,
                note,
                &mut writer,
            )?;
            writer.flush()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        // Publish atomically via hard_link + unlink so an existing trace file can never be
        // overwritten on timestamp collision (POSIX link(2) fails atomically with EEXIST).
        let mut final_path = None;
        for attempt in 0u32..1000 {
            let candidate = match attempt {
                0 => self.output_dir.join(format!("{stamp}.jsonl")),
                1 => self.output_dir.join(format!("{stamp}-{ms:03}.jsonl")),
                n => self
                    .output_dir
                    .join(format!("{stamp}-{ms:03}-{}.jsonl", n - 1)),
            };
            match fs::hard_link(&tmp_path, &candidate) {
                Ok(()) => {
                    final_path = Some(candidate);
                    break;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
            }
        }
        let _ = fs::remove_file(&tmp_path);

        final_path.ok_or_else(|| {
            io::Error::new(
                ErrorKind::AlreadyExists,
                "exhausted unique trace filename candidates",
            )
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SocketCommand {
    Dump(Option<String>),
    Unknown,
}

fn parse_socket_command(bytes: &[u8]) -> SocketCommand {
    let line_end = bytes
        .iter()
        .position(|&b| b == b'\n' || b == b'\r')
        .unwrap_or(bytes.len());
    let text = String::from_utf8_lossy(&bytes[..line_end]);
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("dump") {
        return SocketCommand::Dump(None);
    }
    if let Some(rest) = trimmed
        .strip_prefix("dump")
        .or_else(|| trimmed.strip_prefix("DUMP"))
        && rest.starts_with(char::is_whitespace)
    {
        return SocketCommand::Dump(sanitize_note(rest));
    }
    SocketCommand::Unknown
}

/// Private `$XDG_RUNTIME_DIR` Unix socket accepting `dump [note]\n` commands on demand.
///
/// Only bound when `COSMIC_TOUCHPAD_TRACE` is enabled; removes its own socket path on `Drop`.
pub struct TraceTriggerSocket {
    listener: UnixListener,
    path: PathBuf,
}

impl TraceTriggerSocket {
    pub fn bind_default() -> Option<Self> {
        let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty())?;
        match Self::bind_in_dir(Path::new(&runtime_dir)) {
            Ok(sock) => {
                info!(
                    path = %sock.path.display(),
                    "Listening for touchpad trace dump requests"
                );
                Some(sock)
            }
            Err(err) => {
                warn!(
                    ?err,
                    "Failed to bind touchpad trace trigger socket; trace dumps unavailable"
                );
                None
            }
        }
    }

    fn bind_in_dir(runtime_dir: &Path) -> io::Result<Self> {
        let default_path = runtime_dir.join("cosmic-touchpad-trace.sock");
        let path = if default_path.exists() {
            match UnixStream::connect(&default_path) {
                Err(err) if err.kind() == ErrorKind::ConnectionRefused => {
                    // Prior owner is dead; safe to unlink and reclaim the default path.
                    let _ = fs::remove_file(&default_path);
                    default_path
                }
                _ => {
                    // Another live compositor owns the default socket (or it is not removable).
                    let pid_path = runtime_dir.join(format!(
                        "cosmic-touchpad-trace-{}.sock",
                        std::process::id()
                    ));
                    if pid_path.exists() {
                        let _ = fs::remove_file(&pid_path);
                    }
                    pid_path
                }
            }
        } else {
            default_path
        };

        let listener = UnixListener::bind(&path)?;
        if let Err(err) = fs::set_permissions(&path, Permissions::from_mode(0o600)) {
            let _ = fs::remove_file(&path);
            return Err(err);
        }
        if let Err(err) = listener.set_nonblocking(true) {
            let _ = fs::remove_file(&path);
            return Err(err);
        }

        Ok(Self { listener, path })
    }

    #[cfg(test)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Drains pending client connections without blocking the compositor main loop.
    pub fn handle_readable(
        &self,
        mut on_dump: impl FnMut(Option<&str>) -> Result<PathBuf, DumpError>,
    ) {
        for _ in 0..MAX_ACCEPTS_PER_WAKEUP {
            let (mut stream, _) = match self.listener.accept() {
                Ok(pair) => pair,
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) => {
                    warn!(?err, "Touchpad trace socket accept error");
                    break;
                }
            };

            let _ = stream.set_nonblocking(true);
            let mut buf = [0u8; MAX_SOCKET_CMD_BYTES];
            let cmd = match stream.read(&mut buf) {
                Ok(0) => SocketCommand::Dump(None),
                Ok(n) => parse_socket_command(&buf[..n]),
                Err(err) if err.kind() == ErrorKind::WouldBlock => SocketCommand::Dump(None),
                Err(_) => continue,
            };

            let reply = match cmd {
                SocketCommand::Dump(note) => match on_dump(note.as_deref()) {
                    Ok(path) => format!("OK {}\n", path.display()),
                    Err(DumpError::RateLimited) => "ERR rate_limited\n".to_string(),
                    Err(DumpError::Io(err)) => format!("ERR io:{}\n", err.kind()),
                },
                SocketCommand::Unknown => "ERR unknown_command\n".to_string(),
            };
            let _ = stream.write_all(reply.as_bytes());
        }
    }
}

impl AsFd for TraceTriggerSocket {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.listener.as_fd()
    }
}

impl Drop for TraceTriggerSocket {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use touchpadphysics_linux::{Config as TppConfig, Contact, ContactState, DeviceInfo};

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cosmic-tpp-trace-test-{}-{}",
            std::process::id(),
            tag
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn trace_dumper_jsonl_schema_omits_keycodes_and_writes_atomically() {
        let dir = temp_test_dir("jsonl");
        let mut rec = TraceRecorder::new(300, DEFAULT_MAX_BYTES).expect("valid recorder");
        let mut dumper = TraceFileDumper::new(dir.clone());

        let contact = Contact::new(3, ContactState::MakeTouch, 40.0, 25.0).with_pressure(0.5);
        rec.record_evdev_frame(10_000, "event6", false, &[contact], &[]);
        rec.record_typing(20_000);
        rec.record_focus_changed(25_000);
        rec.record_physics_flags(30_000, 1);
        rec.record_vsync_tick(40_000, 41_000);

        let meta = TraceDeviceMeta {
            sysname: "event6".to_string(),
            name: "PIXA3854:00 093A:0274 Touchpad".to_string(),
            dev_info: DeviceInfo {
                width_mm: 111.4,
                height_mm: 73.0,
                lookback_ns: 0,
                is_clickpad: true,
                x_steps: 1337,
                y_steps: 876,
                firmware_deadband_mm: 0.4,
            },
            config: TppConfig::default(),
            assist_driver: Some("pixart".to_string()),
            heatmap_geom: None,
        };

        let path = dumper
            .try_dump_rate_limited(&rec, &[meta.clone()], Some("false_click"), 100_000)
            .expect("first dump succeeds");
        assert!(path.exists());

        // Second dump within 2 seconds is rate-limited.
        assert!(matches!(
            dumper.try_dump_rate_limited(&rec, &[meta.clone()], None, 500_000_000),
            Err(DumpError::RateLimited)
        ));

        // After 2 seconds, dumping succeeds again and never overwrites an existing trace.
        let path2 = dumper
            .try_dump_rate_limited(&rec, &[meta.clone()], None, 2_500_000_000)
            .expect("dump after 2s succeeds");
        let path3 = dumper
            .dump_to_file(&rec, &[meta], None, 2_500_000_001)
            .expect("back-to-back dump creates distinct file");
        assert!(path2.exists());
        assert!(path3.exists());
        assert_ne!(path, path2);
        assert_ne!(path2, path3);
        assert_ne!(path, path3);

        let contents = fs::read_to_string(&path).expect("read jsonl");
        let lines: Vec<serde_json::Value> = contents
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid json line"))
            .collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(lines[0]["type"], "session_meta");
        assert_eq!(lines[0]["schema_version"], 1);
        assert_eq!(lines[1]["type"], "evdev_frame");
        assert_eq!(lines[2]["type"], "typing");
        assert!(lines[2].get("keycode").is_none());
        assert!(lines[2].get("key").is_none());
        assert_eq!(lines[3]["type"], "focus_changed");
        assert!(lines[3].get("title").is_none());
        assert_eq!(lines[4]["type"], "physics_flags");
        assert_eq!(lines[5]["type"], "vsync_tick");
        assert_eq!(lines[6]["type"], "marker");
        assert_eq!(lines[6]["event"], "incident_dump");
        assert_eq!(lines[6]["note"], "false_click");

        // No temporary .tmp files left behind.
        for entry in fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.ends_with(".tmp"), "orphan tmp file: {name}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trace_trigger_note_sanitization_and_socket_live_fallback() {
        assert_eq!(parse_socket_command(b"dump\n"), SocketCommand::Dump(None));
        assert_eq!(
            parse_socket_command(b"dump false_click while typing\n"),
            SocketCommand::Dump(Some("false_click while typing".to_string()))
        );
        // Slashes and path traversal characters are stripped from notes.
        assert_eq!(
            parse_socket_command(b"dump ../../../etc/passwd\n"),
            SocketCommand::Dump(Some("......etcpasswd".to_string()))
        );
        assert_eq!(
            parse_socket_command(b"delete /tmp/x\n"),
            SocketCommand::Unknown
        );

        // Bind socket, test live-owner PID fallback, and verify Drop unlinks cleanly.
        let dir = temp_test_dir("sock");
        let sock1 = TraceTriggerSocket::bind_in_dir(&dir).expect("bind default sock");
        assert_eq!(sock1.path(), dir.join("cosmic-touchpad-trace.sock"));

        let sock2 = TraceTriggerSocket::bind_in_dir(&dir).expect("bind fallback pid sock");
        assert_ne!(sock2.path(), sock1.path());
        assert!(sock2.path().exists());

        // Trigger a dump over sock1 via UnixStream.
        let mut client = UnixStream::connect(sock1.path()).expect("connect sock1");
        client.write_all(b"dump thumb_graze\n").unwrap();

        let mut seen_note = None;
        sock1.handle_readable(|note| {
            seen_note = note.map(str::to_string);
            Ok(PathBuf::from("/tmp/fake.jsonl"))
        });
        assert_eq!(seen_note.as_deref(), Some("thumb_graze"));

        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert_eq!(reply, "OK /tmp/fake.jsonl\n");

        let p1 = sock1.path().to_path_buf();
        let p2 = sock2.path().to_path_buf();
        drop(sock1);
        drop(sock2);
        assert!(!p1.exists());
        assert!(!p2.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
