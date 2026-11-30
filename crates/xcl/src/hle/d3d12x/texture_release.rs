//! Cold textures made for views by address (`real::resource_at`) give their pages of video
//! memory back when the card is nearly full (`vram::unmap_cold`: their tiles read as zeros from
//! then on), and get them again, with their texels, when a view of one is made or the title
//! writes its memory (`bring_back`). `XCL_TEXTURE_RELEASE=1`; off by default (#2743).
//!
//! Only a texture that can come back whole is taken: a sampled one kept in step with the title's
//! memory (`title_textures`), alone on its pages, never given an unordered access view. One a
//! descriptor of the shared heap still names is taken only when the title's memory behind its
//! first page is gone: XCL does not see a shader sample through a T# the title keeps.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

const PAGE: usize = 0x1_0000;
/// textures one sweep looks at, and takes the pages of, at most
const LOOK: usize = 16384;
const TAKE: usize = 4096;
/// between sweeps, and while the last one left pages wanted
const EVERY_MS: u32 = 1000;
const EVERY_SHORT_MS: u32 = 250;

struct Settings {
    idle_ms: u32,
    idle_frames: Option<u64>,
    below: u64,
}

fn settings() -> Option<&'static Settings> {
    static SET: OnceLock<Option<Settings>> = OnceLock::new();
    SET.get_or_init(|| {
        if !std::env::var("XCL_TEXTURE_RELEASE").is_ok_and(|v| v.trim() == "1") {
            return None;
        }
        let number = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        let idle_ms = number("XCL_TEXTURE_RELEASE_IDLE_MS", 4000).min(u32::MAX as u64 / 2) as u32;
        let idle_frames = std::env::var("XCL_TEXTURE_RELEASE_IDLE_FRAMES").ok().and_then(|v| v.trim().parse().ok());
        let below_mb = number("XCL_TEXTURE_RELEASE_BELOW_MB", 2048);
        crate::xlog_info!(
            "D3D12.X: XCL_TEXTURE_RELEASE=1 - by-address textures not used for {idle_ms} ms{} give their pages back while less than {below_mb} MB of the video memory budget is free",
            idle_frames.map_or(String::new(), |n: u64| format!(" and {n} frames"))
        );
        Some(Settings { idle_ms, idle_frames, below: below_mb << 20 })
    })
    .as_ref()
}

pub(super) fn enabled() -> bool {
    settings().is_some()
}

struct Seen {
    /// when a view of it was last made (`now_ms`), and in which frame
    last: u32,
    last_frame: u64,
    /// when a sweep last looked at it and left it
    looked: u32,
    /// it was given an unordered access view: the GPU may write it
    pinned: bool,
}

static SEEN: Mutex<Option<HashMap<usize, Seen>>> = Mutex::new(None);
/// the textures without pages now; uploads leave them out (`title_textures::refresh_parts`)
static RELEASED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static RELEASED_NOW: AtomicUsize = AtomicUsize::new(0);
/// textures released, pages returned, textures brought back, streamed-out ones among the released
static TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// of the last sweep: textures left because a descriptor still names them
static KEPT_VIEWED: AtomicUsize = AtomicUsize::new(0);

/// Milliseconds of this run, from 1.
fn now_ms() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32 + 1
}

fn frame() -> u64 {
    let (presents, boundaries) = super::present::counters();
    presents.max(boundaries)
}

/// Whether `res` is without its pages now.
pub(super) fn released(res: usize) -> bool {
    RELEASED_NOW.load(Ordering::Relaxed) != 0 && RELEASED.lock().unwrap().as_ref().is_some_and(|s| s.contains(&res))
}

fn forget_released(res: usize, back: bool) {
    if RELEASED.lock().unwrap().as_mut().is_some_and(|s| s.remove(&res)) {
        RELEASED_NOW.fetch_sub(1, Ordering::Relaxed);
        TOTALS[2].fetch_add(back as u64, Ordering::Relaxed);
    }
}

/// A view by address of `res` is made (`uav`: an unordered access view).
pub(super) fn viewed(res: usize, uav: bool) {
    if res == 0 || !enabled() {
        return;
    }
    let (now, frame) = (now_ms(), frame());
    {
        let mut seen = SEEN.lock().unwrap();
        let s = seen.get_or_insert_with(HashMap::new).entry(res).or_insert(Seen { last: now, last_frame: frame, looked: 0, pinned: false });
        (s.last, s.last_frame) = (now, frame);
        s.pinned |= uav;
    }
    if released(res) {
        bring_back(res);
    }
}

/// Views were copied (what each names: its SRV, its UAV): a released texture among them is used again.
pub(super) fn copied(names: &[(usize, usize)]) {
    if RELEASED_NOW.load(Ordering::Relaxed) == 0 {
        return;
    }
    for res in names.iter().flat_map(|&(srv, uav)| [srv, uav]) {
        if released(res) {
            bring_back(res);
        }
    }
}

/// Released texture `res` is used again: its pages are mapped back and all of it goes up from
/// the title's memory before the next submit (one that was superseded since stays as it is).
pub(super) fn bring_back(res: usize) {
    let p = res as *mut c_void;
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&p) }) else { return };
    if let Some(s) = SEEN.lock().unwrap().as_mut().and_then(|seen| seen.get_mut(&res)) {
        (s.last, s.last_frame) = (now_ms(), frame());
    }
    let remap = super::title_textures::upload_again(res);
    // (no pages for it now: it stays released and is asked for again at its next use)
    if remap && !unsafe { super::vram::remap_if_unmapped(r) } {
        return;
    }
    forget_released(res, remap);
}

/// `res` got its pages back another way (`title_textures::forget`: what lay over it went).
pub(super) fn mapped_again(res: usize) {
    if released(res) {
        forget_released(res, true);
    }
}

#[derive(Clone, Copy)]
struct Cold {
    res: usize,
    /// `now_ms` of its last use
    last_use: u32,
    /// pages it alone holds
    pages: usize,
    /// the title's memory behind its first page is gone
    streamed_out: bool,
    /// a descriptor of the shared heap names it
    viewed: bool,
}

/// The textures of `cold` to take the pages of for `need` pages (at most `take` of them): none
/// used within `idle` ms of `now`, none a descriptor names while its memory is there; the
/// streamed-out ones first, then the longest unused.
fn pick(cold: &[Cold], now: u32, idle: u32, need: usize, take: usize) -> Vec<Cold> {
    let mut may: Vec<Cold> = cold
        .iter()
        .filter(|c| c.pages != 0 && c.last_use < now && now - c.last_use >= idle && (c.streamed_out || !c.viewed))
        .copied()
        .collect();
    may.sort_by_key(|c| (!c.streamed_out, c.last_use));
    let mut got = 0;
    may.into_iter()
        .take(take)
        .take_while(|c| {
            let more = got < need;
            got += c.pages;
            more
        })
        .collect()
}

/// Pages to give back so that `below` bytes of `budget` are free again (0: no budget known).
fn pages_wanted(usage: u64, budget: u64, below: u64, spare: usize) -> usize {
    if budget == 0 {
        return 0;
    }
    let over = usage.saturating_add(below).saturating_sub(budget);
    usize::try_from(over.div_ceil(PAGE as u64)).unwrap_or(usize::MAX).saturating_sub(spare)
}

/// Whether a sweep is due at `now`: one went at `last`, and left pages wanted (`short`) or not.
fn due(now: u32, last: u32, short: bool) -> bool {
    last == 0 || now.saturating_sub(last) >= if short { EVERY_SHORT_MS } else { EVERY_MS }
}

/// Once a second, before the title's GPU work: while the card is nearly full, cold textures
/// give their pages back (four times a second while a sweep did not find enough of them).
pub(super) unsafe fn sweep() {
    let Some(set) = settings() else { return };
    static LAST: Mutex<(u32, bool)> = Mutex::new((0, false));
    let now = now_ms();
    {
        let mut last = LAST.lock().unwrap();
        if !due(now, last.0, last.1) {
            return;
        }
        *last = (now, false);
    }
    note();
    let Some(video) = super::memory_report::local_segment() else { return };
    let need = pages_wanted(video.usage, video.budget, set.below, super::vram::spare_pages());
    if need == 0 || !super::console_heap::all_views_shared() {
        return;
    }
    let frame = frame();
    let mut old: Vec<(usize, u32, u32)> = SEEN
        .lock()
        .unwrap()
        .iter()
        .flatten()
        .filter(|(_, s)| {
            !s.pinned
                && now.saturating_sub(s.last.max(s.looked)) >= set.idle_ms
                && set.idle_frames.is_none_or(|n| frame.saturating_sub(s.last_frame) >= n)
        })
        .map(|(&res, s)| (res, s.last, s.last.max(s.looked)))
        .collect();
    old.sort_unstable_by_key(|o| o.2);
    old.truncate(LOOK);
    let names: Vec<usize> = old.iter().map(|o| o.0).collect();
    let states = super::title_textures::cold_states(&names);
    let pages = super::vram::sole_pages(&names);
    let cold: Vec<Cold> = old
        .iter()
        .zip(states)
        .zip(pages)
        .filter_map(|((&(res, last_use, _), state), pages)| {
            Some(Cold { res, last_use, pages, streamed_out: state?, viewed: super::console_heap::names_resource(res) })
        })
        .collect();
    KEPT_VIEWED.store(cold.iter().filter(|c| c.pages != 0 && c.viewed && !c.streamed_out).count(), Ordering::Relaxed);
    let picked = pick(&cold, now, set.idle_ms, need, TAKE);
    LAST.lock().unwrap().1 = picked.iter().map(|c| c.pages).sum::<usize>() < need;
    let picked: Vec<(Cold, ID3D12Resource)> = {
        let mut seen = SEEN.lock().unwrap();
        let Some(seen) = seen.as_mut() else { return };
        for res in &names {
            if let Some(s) = seen.get_mut(res) {
                s.looked = now;
            }
        }
        let picked: Vec<(Cold, ID3D12Resource)> = picked
            .into_iter()
            .filter(|c| seen.get(&c.res).is_some_and(|s| s.last == c.last_use && !s.pinned))
            .filter_map(|c| {
                let p = c.res as *mut c_void;
                Some((c, ID3D12Resource::from_raw_borrowed(&p)?.clone()))
            })
            .collect();
        RELEASED.lock().unwrap().get_or_insert_with(HashSet::new).extend(picked.iter().map(|(c, _)| c.res));
        RELEASED_NOW.fetch_add(picked.len(), Ordering::Relaxed);
        picked
    };
    let resources: Vec<ID3D12Resource> = picked.iter().map(|(_, r)| r.clone()).collect();
    let gave = super::vram::unmap_cold(&resources);
    let mut viewed_meanwhile = Vec::new();
    for ((c, _), gave) in picked.iter().zip(gave) {
        if gave == 0 {
            forget_released(c.res, false);
            continue;
        }
        TOTALS[0].fetch_add(1, Ordering::Relaxed);
        TOTALS[1].fetch_add(gave as u64, Ordering::Relaxed);
        TOTALS[3].fetch_add(c.streamed_out as u64, Ordering::Relaxed);
        // a view made since the pick found it with its pages still mapped
        if SEEN.lock().unwrap().as_ref().is_some_and(|seen| seen.get(&c.res).is_some_and(|s| s.last != c.last_use || s.pinned)) {
            viewed_meanwhile.push(c.res);
        }
    }
    for res in viewed_meanwhile {
        if RELEASED.lock().unwrap().get_or_insert_with(HashSet::new).insert(res) {
            RELEASED_NOW.fetch_add(1, Ordering::Relaxed);
        }
        bring_back(res);
    }
}

fn totals() -> [u64; 4] {
    TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed))
}

/// Every 5 s in which textures were released or brought back: a line of what went and came.
fn note() {
    static SAID: Mutex<Option<(Instant, [u64; 4])>> = Mutex::new(None);
    let mut said = SAID.lock().unwrap();
    let now = Instant::now();
    let (at, before) = *said.get_or_insert((now, [0; 4]));
    let t = totals();
    if t == before || now.duration_since(at) < Duration::from_secs(5) {
        return;
    }
    *said = Some((now, t));
    crate::xlog_info!(
        "D3D12.X: texture release: {} cold by-address textures gave back {} MB ({} of them streamed out), {} brought back; {} so far, {} without pages now; {} left with theirs at the last look: a descriptor names them",
        t[0] - before[0],
        (t[1] - before[1]) as usize * PAGE >> 20,
        t[3] - before[3],
        t[2] - before[2],
        t[0],
        RELEASED_NOW.load(Ordering::Relaxed),
        KEPT_VIEWED.load(Ordering::Relaxed)
    );
}

/// For `vram::page_owners`: what went and came so far (None: the switch is off).
pub(super) fn owners_note() -> Option<String> {
    enabled().then(|| {
        let t = totals();
        format!("{} cold textures released ({} MB), {} brought back, {} without pages now", t[0], t[1] as usize * PAGE >> 20, t[2], RELEASED_NOW.load(Ordering::Relaxed))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cold(res: usize, last_use: u32, pages: usize, streamed_out: bool, viewed: bool) -> Cold {
        Cold { res, last_use, pages, streamed_out, viewed }
    }

    fn picked(cold: &[Cold], now: u32, idle: u32, need: usize) -> Vec<usize> {
        pick(cold, now, idle, need, usize::MAX).iter().map(|c| c.res).collect()
    }

    #[test]
    fn nothing_goes_without_pressure() {
        assert!(picked(&[cold(1, 0, 4, true, false)], 1000, 600, 0).is_empty());
        assert_eq!(pages_wanted(15 << 30, 16 << 30, 1 << 30, 0), 0);
        assert_eq!(pages_wanted(15 << 30, 0, 1 << 30, 0), 0, "no budget known");
    }

    #[test]
    fn pressure_is_the_headroom_missing_less_the_spare_pages() {
        assert_eq!(pages_wanted((15 << 30) + (64 << 20), 16 << 30, 1 << 30, 0), 1024);
        assert_eq!(pages_wanted((15 << 30) + (64 << 20), 16 << 30, 1 << 30, 1000), 24);
        assert_eq!(pages_wanted(17 << 30, 16 << 30, 1 << 30, 1 << 20), 0);
    }

    #[test]
    fn streamed_out_textures_go_first_then_the_longest_unused() {
        let all = [cold(1, 100, 2, false, false), cold(2, 50, 2, false, false), cold(3, 300, 2, true, false), cold(4, 200, 2, true, true)];
        assert_eq!(picked(&all, 1000, 600, 2), [4]);
        assert_eq!(picked(&all, 1000, 600, 5), [4, 3, 2]);
        assert_eq!(picked(&all, 1000, 600, 100), [4, 3, 2, 1]);
    }

    #[test]
    fn a_texture_used_within_the_idle_time_or_just_now_stays() {
        let all = [cold(1, 401, 8, true, false), cold(2, 400, 8, false, false), cold(3, 1000, 8, true, false)];
        assert_eq!(picked(&all, 1000, 600, 100), [2]);
        assert!(picked(&all, 1000, 0, 100).iter().all(|&res| res != 3), "used just now");
        assert_eq!(picked(&all, 1000, 0, 100), [1, 2]);
    }

    #[test]
    fn a_texture_a_descriptor_names_goes_only_once_streamed_out() {
        let all = [cold(1, 0, 8, false, true), cold(2, 0, 8, true, true)];
        assert_eq!(picked(&all, 1000, 600, 100), [2]);
    }

    #[test]
    fn a_sweep_that_left_pages_wanted_is_followed_sooner() {
        assert!(due(5, 0, false), "the first");
        assert!(!due(1999, 1000, false) && due(2000, 1000, false));
        assert!(!due(1249, 1000, true) && due(1250, 1000, true));
    }

    #[test]
    fn a_texture_without_pages_of_its_own_stays() {
        assert!(picked(&[cold(1, 0, 0, true, false)], 1000, 600, 100).is_empty());
    }

    #[test]
    fn a_sweep_takes_no_more_textures_than_its_share() {
        let all: Vec<Cold> = (0..10).map(|k| cold(k, k as u32, 1, false, false)).collect();
        assert_eq!(pick(&all, 1000, 600, 100, 3).iter().map(|c| c.res).collect::<Vec<_>>(), [0, 1, 2]);
    }
}
