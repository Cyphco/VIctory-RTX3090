//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, OpenThread, SetThreadPriority, SetThreadSelectedCpuSets,
        THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let part = part_of(what);
    let priority = helper_priority().or_else(|| (part != Part::Beside).then(|| priority_of(part, lane_priority())));
    if let Some(priority) = priority {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_LANE_PRIORITY / VICTORY_HELPER_PRIORITY)");
    }
    // SAFETY: our own thread; the handle stays open for `settle`.
    let handle = unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if !handle.is_null() {
        ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((handle as usize, part));
    }
    if stage() < from {
        return;
    }
    let (fast, of) = fast_sets();
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

fn fast_sets() -> &'static (Vec<u32>, usize) {
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    })
}

/// Whether the submitting thread and those it waits for run at a priority the
/// title's threads do not stand above (`VICTORY_LANE_PRIORITY`, on; `0`: as
/// before).
fn lane_priority() -> bool {
    crate::toggled!("VICTORY_LANE_PRIORITY")
}

/// What a thread that asked is to the frame, for its priority
/// ([`lane_priority`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    /// The submitting thread.
    Lane,
    /// One it or the title waits for.
    Helper,
    /// One whose work nothing waits for at once.
    Beside,
}

fn part_of(what: &str) -> Part {
    match what {
        "victory-submit" => Part::Lane,
        "victory-textures" | "victory-list" | "victory-records" | "victory-views" => Part::Beside,
        _ => Part::Helper,
    }
}

fn priority_of(part: Part, raised: bool) -> i32 {
    match (part, raised) {
        (Part::Lane, true) => 2,
        (Part::Lane, false) | (Part::Helper, true) => 1,
        _ => 0,
    }
}

/// Threads that asked: a handle of each, and what it is to the frame.
static ASKED: std::sync::Mutex<Vec<(usize, Part)>> = std::sync::Mutex::new(Vec::new());

/// Whether the list translators run at "above normal" (`VICTORY_LIST_PRIORITY=1`;
/// off: at normal, as before).
fn list_priority() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LIST_PRIORITY") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LIST_PRIORITY"))
}

/// Whether the list translators prefer the processors the threads a frame
/// waits for do not (`VICTORY_LIST_OTHER=1`; off: any processor unless stage>=3).
fn list_other() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LIST_OTHER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LIST_OTHER"))
}

/// The processor sets a list translator is told (empty: any).
fn list_sets(sets: &[(u32, u8)], fast: &[u32], other: bool, stage: u32) -> Vec<u32> {
    match other {
        true if !fast.is_empty() => sets.iter().map(|s| s.0).filter(|id| !fast.contains(id)).collect(),
        _ if stage >= 3 => fast.to_vec(),
        _ => Vec::new(),
    }
}

/// The calling thread translates lists: it is told its processors and its
/// priority now and as they change ([`list_priority`], [`list_other`]).
pub(crate) fn translates() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    // SAFETY: our own thread; the handle stays open for `settle`.
    let thread = unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        return;
    }
    LISTS.lock().unwrap_or_else(|e| e.into_inner()).push(thread as usize);
    lists_settle();
}

static LISTS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

fn lists_settle() {
    use windows_sys::Win32::System::Threading::{SetThreadPriority, SetThreadSelectedCpuSets};
    static ASKED_FOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(list_priority() || list_other() || stage() >= 3 || ASKED_FOR.load(std::sync::atomic::Ordering::Relaxed)) {
        return;
    }
    ASKED_FOR.store(true, std::sync::atomic::Ordering::Relaxed);
    let sets = cpu_sets();
    let own = list_sets(&sets, &fast_of(&sets), list_other(), stage());
    for &thread in LISTS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        // SAFETY: a handle kept open, and the system's own set ids (none: all).
        unsafe {
            SetThreadSelectedCpuSets(thread as _, if own.is_empty() { std::ptr::null() } else { own.as_ptr() }, own.len() as u32);
            SetThreadPriority(thread as _, i32::from(list_priority()));
        }
    }
}

/// Reapplies thread priorities and list-translator processor placement after
/// live `VICTORY_AB` switch updates.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::SetThreadPriority;
    lists_settle();
    if helper_priority().is_none() {
        let raised = lane_priority();
        for &(thread, part) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if part != Part::Beside {
                // SAFETY: a handle kept open.
                unsafe { SetThreadPriority(thread as _, priority_of(part, raised)) };
            }
        }
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn the_lane_stands_level_with_the_titles_workers() {
        let of = |what| priority_of(part_of(what), true);
        assert_eq!((of("victory-submit"), of("victory-wide"), of("victory-land")), (2, 1, 1));
        assert_eq!((of("victory-relay"), of("victory-heap-sync"), of("victory-textures")), (1, 1, 0));
        let before = |what| priority_of(part_of(what), false);
        assert_eq!((before("victory-submit"), before("victory-wide")), (1, 0));
    }

    #[test]
    fn translators_prefer_the_cores_the_frame_does_not_wait_on() {
        let sets: Vec<(u32, u8)> = (0..24).map(|n| (256 + n, u8::from(n < 8))).collect();
        let fast = fast_of(&sets);
        assert_eq!(list_sets(&sets, &fast, true, 2), (264..280).collect::<Vec<u32>>());
        assert_eq!(list_sets(&sets, &fast, true, 3), (264..280).collect::<Vec<u32>>());
        assert!(list_sets(&sets, &fast, false, 2).is_empty());
        assert_eq!(list_sets(&sets, &fast, false, 3), fast);
        assert!(list_sets(&sets, &[], true, 2).is_empty());
        let run = std::thread::spawn(translates);
        run.join().unwrap();
        settle();
    }
}
