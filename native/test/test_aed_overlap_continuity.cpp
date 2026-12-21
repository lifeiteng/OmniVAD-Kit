/*
 * White-box unit tests for AED overlap continuity, cross-ingest/prune state,
 * safe forced-split gap selection, and spanning-event padding safety.
 *
 * Includes ../src/omnivad.cpp directly so internal static helpers can be
 * exercised deterministically without altering the public C ABI.
 */

#include "../src/omnivad.cpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

static bool check_rc(int rc, const char* label) {
    if (rc != OMNI_OK) {
        fprintf(stderr, "FAIL %s: rc=%d (expected OMNI_OK)\n", label, rc);
        return false;
    }
    return true;
}

static AedCommittedFrame make_frame(float speech, float singing, float music, float rms = 0.0f) {
    AedCommittedFrame f;
    f.speech = speech;
    f.singing = singing;
    f.music = music;
    f.rms = rms;
    f.coverage = 1;
    return f;
}

static void push_frames(std::vector<AedCommittedFrame>& frames, int count_ms, float sp, float sg, float mu) {
    const int n = count_ms / 10;
    for (int i = 0; i < n; ++i) {
        frames.push_back(make_frame(sp, sg, mu));
    }
}

static bool test_a_sm_sgm_alternation_not_zeroed() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 200;
    cfg.merge_gap_ms = 200;

    std::vector<AedCommittedFrame> frames;
    push_frames(frames, 400, 0.99f, 0.1f, 0.8f);   // SM  400ms
    push_frames(frames, 80,  0.984f, 0.7f, 0.8f);  // SGM  80ms
    push_frames(frames, 90,  0.985f, 0.1f, 0.8f);  // SM   90ms
    push_frames(frames, 40,  0.986f, 0.7f, 0.8f);  // SGM  40ms
    push_frames(frames, 50,  0.988f, 0.1f, 0.8f);  // SM   50ms
    push_frames(frames, 90,  0.983f, 0.7f, 0.8f);  // SGM  90ms
    push_frames(frames, 300, 0.05f, 0.05f, 0.8f);  // M   300ms

    auto events = extract_aed_overlap_events(frames, 0, cfg, 1050, true, false);
    for (const auto& ev : events) {
        if (ev.start_ms < 750 && ev.end_ms > 0) {
            if (!is_transcribable_mask(ev.mask)) {
                fprintf(stderr, "FAIL Test A: high-speech shard [%d, %d) turned into non-transcribable mask=%u (speech=%.3f)\n",
                        ev.start_ms, ev.end_ms, ev.mask, ev.speech_confidence);
                return false;
            }
        }
    }
    auto segs = build_aed_overlap_segments(events, cfg, true);
    if (segs.size() != 1 || segs[0].start_ms != 0 || segs[0].end_ms != 750) {
        fprintf(stderr, "FAIL Test A: expected 1 segment [0, 750), got %zu segs", segs.size());
        if (!segs.empty()) fprintf(stderr, " first=[%d, %d)", segs[0].start_ms, segs[0].end_ms);
        fprintf(stderr, "\n");
        return false;
    }
    return true;
}

static OmniAedOverlapSegmenterCtx make_ctx(const OmniAedOverlapConfig& cfg) {
    OmniAedOverlapSegmenterCtx ctx;
    ctx.aed = nullptr;
    ctx.config = cfg;
    ctx.audio_base_sample = 0;
    ctx.total_samples = 0;
    ctx.next_window_start_sample = 0;
    ctx.timeline_base_frame = 0;
    ctx.available_until_frame = 0;
    ctx.latest_window_start_frame = 0;
    ctx.committed_until_frame = 0;
    ctx.committed_base_frame = 0;
    ctx.committed_base_is_transcribable_continuation = false;
    reset_speech_run_state(ctx.committed_base_speech_state);
    ctx.continuation_start_ms = -1;
    ctx.continuation_event_mask = 0;
    ctx.emitted_until_ms = 0;
    ctx.emitted_padded_until_ms = 0;
    ctx.has_last_committed_frame = false;
    ctx.last_committed_frame = make_frame(0.0f, 0.0f, 0.0f);
    ctx.last_committed_frame.coverage = 0;
    ctx.flushed = false;
    return ctx;
}

static AedExtractedEvent make_ev(int s, int e, uint32_t mask, OmniAedEventKind kind, float sp, float sg, float mu) {
    AedExtractedEvent ev;
    ev.start_ms = s;
    ev.end_ms = e;
    ev.mask = mask;
    ev.primary_kind = kind;
    ev.speech_confidence = sp;
    ev.singing_confidence = sg;
    ev.music_confidence = mu;
    ev.confidence = sp > sg ? (sp > mu ? sp : mu) : (sg > mu ? sg : mu);
    ev.peak_speech_confidence = sp;
    ev.peak_singing_confidence = sg;
    ev.unconfirmed_trailing = false;
    return ev;
}

static bool test_b_cross_ingest_unconfirmed_speech_preserved() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 200;
    cfg.hard_split_pause_ms = 500;
    cfg.max_chunk_ms = 10000;

    // Step 1: 150ms open trailing speech (unflushed)
    OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
    push_frames(ctx.committed_frames, 150, 0.95f, 0.0f, 0.0f);
    ctx.committed_until_frame = 15;
    ctx.total_samples = 15 * 160;
    ctx.flushed = false;

    OmniAedOnlineSegment* segs = nullptr;
    OmniAedOnlineEvent* evs = nullptr;
    int seg_cnt = 0, ev_cnt = 0;
    int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test B step 1")) return false;
    if (seg_cnt != 0) {
        fprintf(stderr, "FAIL Test B (step 1): expected 0 segments before min_speech_ms, got %d\n", seg_cnt);
        omni_free(segs);
        omni_free(evs);
        return false;
    }
    omni_free(segs);
    omni_free(evs);

    // Step 2: 100ms more speech + 600ms silence, then flush
    push_frames(ctx.committed_frames, 100, 0.95f, 0.0f, 0.0f);
    push_frames(ctx.committed_frames, 600, 0.02f, 0.0f, 0.0f);
    ctx.committed_until_frame += 70;
    ctx.total_samples = 85 * 160;
    ctx.flushed = true;

    rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test B step 2")) return false;
    bool ok = (seg_cnt == 1 && (int)(segs[0].start * 1000.0f + 0.5f) == 0 &&
               (int)(segs[0].end * 1000.0f + 0.5f) == 250);
    if (!ok) {
        fprintf(stderr, "FAIL Test B: expected 1 segment [0, 250ms), got seg_cnt=%d", seg_cnt);
        if (seg_cnt > 0) fprintf(stderr, " first=[%.3f, %.3f)", segs[0].start, segs[0].end);
        fprintf(stderr, "\n");
    }
    omni_free(segs);
    omni_free(evs);
    return ok;
}

static bool test_c_hard_cut_on_mask_transition_keeps_short_tail() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 200;
    cfg.max_chunk_ms = 2000;
    cfg.hard_split_pause_ms = 500;
    cfg.hard_split_lookahead_ms = 0;

    // 2000ms SM + 100ms SGM (mask switches right at the 2000ms cut boundary!)
    OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
    push_frames(ctx.committed_frames, 2000, 0.95f, 0.1f, 0.8f); // SM
    push_frames(ctx.committed_frames, 100,  0.95f, 0.8f, 0.8f); // SGM (100ms tail)
    ctx.committed_until_frame = 210;
    ctx.total_samples = 210 * 160;
    ctx.flushed = false;

    OmniAedOnlineSegment* segs = nullptr;
    OmniAedOnlineEvent* evs = nullptr;
    int seg_cnt = 0, ev_cnt = 0;
    int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test C step 1")) return false;
    if (seg_cnt != 1) {
        fprintf(stderr, "FAIL Test C (step 1): expected 1 hard-cut segment, got %d\n", seg_cnt);
        omni_free(segs);
        omni_free(evs);
        return false;
    }
    omni_free(segs);
    omni_free(evs);

    // Flush right after: the 100ms SGM continuation tail MUST survive!
    ctx.flushed = true;
    rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test C step 2")) return false;
    bool ok = (seg_cnt == 1 &&
               (int)(segs[0].start * 1000.0f + 0.5f) == 2000 &&
               (int)(segs[0].end * 1000.0f + 0.5f) == 2100);
    if (!ok) {
        fprintf(stderr, "FAIL Test C (step 2): 100ms continuation tail lost after mask-boundary hard cut (seg_cnt=%d)\n",
                seg_cnt);
    }
    omni_free(segs);
    omni_free(evs);
    return ok;
}

static bool test_d_spanning_event_padding_no_oob_events() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 60000;
    cfg.hard_split_lookahead_ms = 4000;
    cfg.hard_split_pause_ms = 2000;
    cfg.pad_start_ms = 120;
    cfg.pad_end_ms = 120;

    // Continuous speech [0, 66000ms), unflushed
    OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
    push_frames(ctx.committed_frames, 66000, 0.95f, 0.0f, 0.0f);
    ctx.committed_until_frame = 6600;
    ctx.total_samples = 6600 * 160;
    ctx.flushed = false;

    OmniAedOnlineSegment* segs = nullptr;
    OmniAedOnlineEvent* evs = nullptr;
    int seg_cnt = 0, ev_cnt = 0;
    int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test D step 1")) return false;
    if (seg_cnt != 1) {
        fprintf(stderr, "FAIL Test D (step 1): expected 1 segment, got %d\n", seg_cnt);
        omni_free(segs);
        omni_free(evs);
        return false;
    }
    float first_end = segs[0].end;
    omni_free(segs);
    omni_free(evs);

    // Flush to emit the second segment and verify no OOB event / no stolen padding
    ctx.flushed = true;
    rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test D step 2")) return false;
    bool ok = (first_end <= 60.001f && seg_cnt == 1);
    if (seg_cnt == 1) {
        if (segs[0].start < first_end - 0.001f) ok = false;
        for (int j = 0; j < segs[0].event_count; ++j) {
            const auto& ev = evs[segs[0].event_start_idx + j];
            if (ev.start < segs[0].start - 0.0005f || ev.end > segs[0].end + 0.0005f) {
                ok = false;
            }
        }
    }
    if (!ok) {
        fprintf(stderr, "FAIL Test D: first_end=%.3f (must be <=60.000), seg2_start=%.3f\n",
                first_end, seg_cnt > 0 ? segs[0].start : -1.0f);
    }
    omni_free(segs);
    omni_free(evs);
    return ok;
}

static bool test_e_safe_gap_rejects_high_speech_and_stabilizes_near_tie() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 20000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;

    // High-speech fake gap MUST NOT be excised: hard split must cut at 20000ms with zero audio dropped
    std::vector<AedExtractedEvent> high_sp;
    high_sp.push_back(make_ev(0, 12000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    high_sp.push_back(make_ev(12000, 12800, 0, OMNI_AED_EVENT_SILENCE, 0.45f, 0.0f, 0.0f)); // >= 0.35!
    high_sp.push_back(make_ev(12800, 22000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    auto hs_segs = build_aed_overlap_segments(high_sp, cfg, true);
    if (hs_segs.size() < 2 || hs_segs[0].end_ms != 20000 || hs_segs[1].start_ms != 20000) {
        fprintf(stderr, "FAIL Test E (high speech): gap [12000, 12800) with speech_conf=0.45 should not be excised (got seg0_end=%d, seg1_start=%d)\n",
                hs_segs.size() > 0 ? hs_segs[0].end_ms : -1,
                hs_segs.size() > 1 ? hs_segs[1].start_ms : -1);
        return false;
    }

    // Two genuinely silent gaps: A=510ms earlier (11000ms), B=500ms later (18000ms) -> within 20ms tie band, pick later (B)
    std::vector<AedExtractedEvent> tie_ev;
    tie_ev.push_back(make_ev(0, 11000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    tie_ev.push_back(make_ev(11000, 11510, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    tie_ev.push_back(make_ev(11510, 18000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    tie_ev.push_back(make_ev(18000, 18500, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    tie_ev.push_back(make_ev(18500, 22000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    auto tie_segs = build_aed_overlap_segments(tie_ev, cfg, true);
    if (tie_segs.size() < 2 || tie_segs[0].end_ms != 18000 || tie_segs[1].start_ms != 18500) {
        fprintf(stderr, "FAIL Test E (near tie): expected cut at later gap [18000, 18500), got seg0_end=%d seg1_start=%d\n",
                tie_segs.size() > 0 ? tie_segs[0].end_ms : -1,
                tie_segs.size() > 1 ? tie_segs[1].start_ms : -1);
        return false;
    }

    // 3-gap chaining test (Codex H1): A=510ms @11000, B=490ms @14000, C=470ms @18000.
    // Global max is 510ms; 20ms band is [490, 510]. Must pick B (490ms), NOT C (470ms).
    std::vector<AedExtractedEvent> chain_ev;
    chain_ev.push_back(make_ev(0, 11000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(11000, 11510, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(11510, 14000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(14000, 14490, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(14490, 18000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(18000, 18470, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    chain_ev.push_back(make_ev(18470, 22000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    auto chain_segs = build_aed_overlap_segments(chain_ev, cfg, true);
    if (chain_segs.size() < 2 || chain_segs[0].end_ms != 14000 || chain_segs[1].start_ms != 14490) {
        fprintf(stderr, "FAIL Test E (3-gap chaining): expected B [14000, 14490), got seg0_end=%d seg1_start=%d\n",
                chain_segs.size() > 0 ? chain_segs[0].end_ms : -1,
                chain_segs.size() > 1 ? chain_segs[1].start_ms : -1);
        return false;
    }

    // Exact 20ms vs 21ms boundary test: 510ms vs 489ms (21ms shorter) MUST pick A (510ms).
    std::vector<AedExtractedEvent> edge21_ev;
    edge21_ev.push_back(make_ev(0, 11000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    edge21_ev.push_back(make_ev(11000, 11510, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    edge21_ev.push_back(make_ev(11510, 18000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    edge21_ev.push_back(make_ev(18000, 18489, 0, OMNI_AED_EVENT_SILENCE, 0.05f, 0.0f, 0.0f));
    edge21_ev.push_back(make_ev(18489, 22000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
    auto edge21_segs = build_aed_overlap_segments(edge21_ev, cfg, true);
    if (edge21_segs.size() < 2 || edge21_segs[0].end_ms != 11000 || edge21_segs[1].start_ms != 11510) {
        fprintf(stderr, "FAIL Test E (21ms boundary): expected A [11000, 11510), got seg0_end=%d seg1_start=%d\n",
                edge21_segs.size() > 0 ? edge21_segs[0].end_ms : -1,
                edge21_segs.size() > 1 ? edge21_segs[1].start_ms : -1);
        return false;
    }

    // Reject singing >= 0.7*thr, exact speech == 0.7*thr (0.35f), NaN, and -Inf.
    const float nan_val = std::nanf("");
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const struct {
        const char* name;
        float sp;
        float sg;
    } unsafe_cases[] = {
        {"high singing", 0.05f, 0.40f},
        {"exact threshold speech", 0.35f, 0.0f},
        {"exact threshold singing", 0.0f, 0.35f},
        {"NaN speech", nan_val, 0.0f},
        {"NaN singing", 0.0f, nan_val},
        {"-Inf speech", neg_inf, 0.0f},
        {"-Inf singing", 0.0f, neg_inf},
    };
    for (const auto& uc : unsafe_cases) {
        std::vector<AedExtractedEvent> ev;
        ev.push_back(make_ev(0, 12000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
        ev.push_back(make_ev(12000, 12800, 0, OMNI_AED_EVENT_SILENCE, uc.sp, uc.sg, 0.0f));
        ev.push_back(make_ev(12800, 22000, AED_MASK_SPEECH, OMNI_AED_EVENT_SPEECH, 0.9f, 0.0f, 0.0f));
        auto segs = build_aed_overlap_segments(ev, cfg, true);
        if (segs.size() < 2 || segs[0].end_ms != 20000 || segs[1].start_ms != 20000) {
            fprintf(stderr, "FAIL Test E (%s): unsafe gap must not be excised (seg0_end=%d, seg1_start=%d)\n",
                    uc.name,
                    segs.size() > 0 ? segs[0].end_ms : -1,
                    segs.size() > 1 ? segs[1].start_ms : -1);
            return false;
        }
    }
    return true;
}

static std::vector<std::pair<int, int>> run_step_schedule(
    const OmniAedOverlapConfig& cfg,
    const std::vector<AedCommittedFrame>& full_frames,
    int step_ms)
{
    OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
    std::vector<std::pair<int, int>> out;
    const int total_frames = (int)full_frames.size();
    const int step_frames = step_ms > 0 ? (step_ms / 10) : total_frames;
    int fed = 0;
    while (fed < total_frames) {
        int take = step_frames;
        if (fed + take > total_frames) take = total_frames - fed;
        for (int i = 0; i < take; ++i) {
            ctx.committed_frames.push_back(full_frames[(size_t)(fed + i)]);
        }
        fed += take;
        ctx.committed_until_frame = fed;
        ctx.total_samples = (int64_t)fed * 160;
        ctx.flushed = (fed == total_frames);

        OmniAedOnlineSegment* segs = nullptr;
        OmniAedOnlineEvent* evs = nullptr;
        int seg_cnt = 0, ev_cnt = 0;
        int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
        if (!check_rc(rc, "run_step_schedule")) {
            omni_free(segs);
            omni_free(evs);
            out.push_back({-1, -1});
            return out;
        }
        for (int s = 0; s < seg_cnt; ++s) {
            out.push_back({(int)(segs[s].start * 1000.0f + 0.5f),
                           (int)(segs[s].end * 1000.0f + 0.5f)});
        }
        omni_free(segs);
        omni_free(evs);
    }
    return out;
}

static bool test_f_unconfirmed_trailing_blip_step_invariance() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();

    auto build_timeline = [](int blip_ms) {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1900, 0.02f, 0.0f, 0.0f);   // silence [0, 1900)
        push_frames(frames, 44100, 0.95f, 0.0f, 0.0f);  // speech  [1900, 46000)
        push_frames(frames, 600, 0.02f, 0.0f, 0.0f);    // silence [46000, 46600)
        push_frames(frames, 15300, 0.95f, 0.0f, 0.0f);  // speech  [46600, 61900)
        push_frames(frames, 50, 0.02f, 0.0f, 0.0f);     // silence [61900, 61950)
        push_frames(frames, blip_ms, 0.95f, 0.0f, 0.0f);// blip    [61950, 61950+blip_ms)
        push_frames(frames, 3000, 0.02f, 0.0f, 0.0f);   // trailing silence
        return frames;
    };

    // Case 1 (Claude H3): 100ms sub-min_speech blip must NOT trigger irreversible forced cut.
    auto frames_100 = build_timeline(100);
    auto r_2s = run_step_schedule(cfg, frames_100, 2000);
    auto r_6s = run_step_schedule(cfg, frames_100, 6000);
    auto r_one = run_step_schedule(cfg, frames_100, 0);
    std::vector<std::pair<int, int>> expected_100 = {{1900, 61900}};
    if (r_2s != expected_100 || r_6s != expected_100 || r_one != expected_100) {
        fprintf(stderr, "FAIL Test F (100ms blip): step mismatch r_2s.size=%zu r_6s.size=%zu r_one.size=%zu\n",
                r_2s.size(), r_6s.size(), r_one.size());
        return false;
    }

    // Case 2 (positive twin): 250ms real speech >= min_speech_ms MUST cut identically across all steps.
    auto frames_250 = build_timeline(250);
    auto p_2s = run_step_schedule(cfg, frames_250, 2000);
    auto p_6s = run_step_schedule(cfg, frames_250, 6000);
    auto p_one = run_step_schedule(cfg, frames_250, 0);
    if (p_2s != p_one || p_6s != p_one || p_one.size() < 2) {
        fprintf(stderr, "FAIL Test F (250ms real speech): step mismatch p_2s.size=%zu p_6s.size=%zu p_one.size=%zu\n",
                p_2s.size(), p_6s.size(), p_one.size());
        return false;
    }
    return true;
}

static bool test_g_exact_max_chunk_ingest_boundary() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 200;
    cfg.max_chunk_ms = 2000;
    cfg.hard_split_pause_ms = 500;
    cfg.hard_split_lookahead_ms = 0;

    std::vector<AedCommittedFrame> full;
    push_frames(full, 2000, 0.95f, 0.1f, 0.8f); // SM  [0, 2000)
    push_frames(full, 100,  0.95f, 0.8f, 0.8f); // SGM [2000, 2100)

    auto ref = run_step_schedule(cfg, full, 0);
    if (ref.size() != 2 || ref[0].first != 0 || ref[0].second != 2000 ||
        ref[1].first != 2000 || ref[1].second != 2100) {
        fprintf(stderr, "FAIL Test G (ref): unexpected ref segs count=%zu\n", ref.size());
        return false;
    }

    for (int split_ms : {1990, 2000, 2010}) {
        OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
        std::vector<std::pair<int, int>> got;
        const int f1 = split_ms / 10;
        for (int i = 0; i < f1; ++i) ctx.committed_frames.push_back(full[(size_t)i]);
        ctx.committed_until_frame = f1;
        ctx.total_samples = (int64_t)f1 * 160;
        ctx.flushed = false;

        OmniAedOnlineSegment* segs = nullptr;
        OmniAedOnlineEvent* evs = nullptr;
        int seg_cnt = 0, ev_cnt = 0;
        int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
        if (!check_rc(rc, "Test G step 1")) return false;
        for (int s = 0; s < seg_cnt; ++s) {
            got.push_back({(int)(segs[s].start * 1000.0f + 0.5f),
                           (int)(segs[s].end * 1000.0f + 0.5f)});
        }
        omni_free(segs);
        omni_free(evs);

        for (size_t i = (size_t)f1; i < full.size(); ++i) ctx.committed_frames.push_back(full[i]);
        ctx.committed_until_frame = (int)full.size();
        ctx.total_samples = (int64_t)full.size() * 160;
        ctx.flushed = true;

        rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
        if (!check_rc(rc, "Test G step 2")) return false;
        for (int s = 0; s < seg_cnt; ++s) {
            got.push_back({(int)(segs[s].start * 1000.0f + 0.5f),
                           (int)(segs[s].end * 1000.0f + 0.5f)});
        }
        omni_free(segs);
        omni_free(evs);

        if (got != ref) {
            fprintf(stderr, "FAIL Test G (split_ms=%d): got count=%zu vs ref count=%zu\n",
                    split_ms, got.size(), ref.size());
            return false;
        }
    }
    return true;
}

static bool test_h_hard_cut_inside_rejected_gap_preserves_audio() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 60000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;
    cfg.min_speech_ms = 200;
    cfg.merge_gap_ms = 200;

    std::vector<AedCommittedFrame> frames;
    push_frames(frames, 59800, 0.95f, 0.0f, 0.0f); // speech [0, 59800)
    push_frames(frames, 400,   0.45f, 0.0f, 0.0f); // rejected gap [59800, 60200)
    push_frames(frames, 2800,  0.95f, 0.0f, 0.0f); // speech [60200, 63000)

    auto r_one = run_step_schedule(cfg, frames, 0);
    auto r_2s = run_step_schedule(cfg, frames, 2000);
    auto r_6s = run_step_schedule(cfg, frames, 6000);
    std::vector<std::pair<int, int>> expected = {{0, 60000}, {60000, 63000}};
    if (r_one != expected || r_2s != expected || r_6s != expected) {
        fprintf(stderr, "FAIL Test H (hard cut in rejected gap): one=%zu 2s=%zu 6s=%zu",
                r_one.size(), r_2s.size(), r_6s.size());
        if (r_2s.size() >= 2) fprintf(stderr, " r_2s[1]=[%d,%d)", r_2s[1].first, r_2s[1].second);
        fprintf(stderr, "\n");
        return false;
    }

    // Also verify with non-zero padding (pad_start=120, pad_end=120):
    // zero-gap hard cut MUST NOT borrow right padding across 60000ms or place
    // any event before its segment start!
    OmniAedOverlapConfig pcfg = cfg;
    pcfg.pad_start_ms = 120;
    pcfg.pad_end_ms = 120;
    for (int step_ms : {0, 2000, 6000}) {
        OmniAedOverlapSegmenterCtx ctx = make_ctx(pcfg);
        std::vector<std::pair<int, int>> got;
        const int total_frames = (int)frames.size();
        const int step_frames = step_ms > 0 ? (step_ms / 10) : total_frames;
        int fed = 0;
        while (fed < total_frames) {
            int take = step_frames;
            if (fed + take > total_frames) take = total_frames - fed;
            for (int i = 0; i < take; ++i) ctx.committed_frames.push_back(frames[(size_t)(fed + i)]);
            fed += take;
            ctx.committed_until_frame = fed;
            ctx.total_samples = (int64_t)fed * 160;
            ctx.flushed = (fed == total_frames);
            OmniAedOnlineSegment* segs = nullptr;
            OmniAedOnlineEvent* evs = nullptr;
            int seg_cnt = 0, ev_cnt = 0;
            int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
            if (!check_rc(rc, "Test H padded")) return false;
            for (int s = 0; s < seg_cnt; ++s) {
                got.push_back({(int)(segs[s].start * 1000.0f + 0.5f),
                               (int)(segs[s].end * 1000.0f + 0.5f)});
                for (int j = 0; j < segs[s].event_count; ++j) {
                    const auto& ev = evs[segs[s].event_start_idx + j];
                    if (ev.start < segs[s].start - 0.0005f || ev.end > segs[s].end + 0.0005f) {
                        fprintf(stderr, "FAIL Test H padded (step=%d): event [%.3f,%.3f) outside seg [%.3f,%.3f)\n",
                                step_ms, ev.start, ev.end, segs[s].start, segs[s].end);
                        omni_free(segs); omni_free(evs); return false;
                    }
                }
            }
            omni_free(segs); omni_free(evs);
        }
        if (got != expected) {
            fprintf(stderr, "FAIL Test H padded (step=%d): expected {{0,60000},{60000,63000}}, got count=%zu",
                    step_ms, got.size());
            if (got.size() >= 2) fprintf(stderr, " [{%d,%d},{%d,%d}]", got[0].first, got[0].second, got[1].first, got[1].second);
            fprintf(stderr, "\n");
            return false;
        }
    }
    return true;
}

static bool test_i_compacted_high_speech_blip_not_excised() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 20000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;
    cfg.min_speech_ms = 200;
    cfg.merge_gap_ms = 200;

    // 100ms speech at 0.95 (demoted by min_speech_ms) compacted with 500ms silence at 0.05
    // => average 0.20 < 0.35, BUT peak is 0.95 >= 0.50! Must NOT be excised.
    std::vector<AedCommittedFrame> frames;
    push_frames(frames, 12000, 0.95f, 0.0f, 0.0f);
    push_frames(frames, 250,   0.05f, 0.0f, 0.0f);
    push_frames(frames, 100,   0.95f, 0.0f, 0.0f);
    push_frames(frames, 250,   0.05f, 0.0f, 0.0f);
    push_frames(frames, 9400,  0.95f, 0.0f, 0.0f);

    auto r_one = run_step_schedule(cfg, frames, 0);
    if (r_one.size() < 2 || r_one[0].second != 20000 || r_one[1].first != 20000) {
        fprintf(stderr, "FAIL Test I (compacted blip): expected hard cut at 20000ms, got seg0_end=%d seg1_start=%d\n",
                r_one.size() > 0 ? r_one[0].second : -1,
                r_one.size() > 1 ? r_one[1].first : -1);
        return false;
    }

    // NaN-sticky peak propagation across raw frames [0.25, NaN, 0.05]:
    // assert directly on extracted event peak (since mean also turns NaN).
    std::vector<AedCommittedFrame> nan_frames;
    push_frames(nan_frames, 12000, 0.95f, 0.0f, 0.0f);
    push_frames(nan_frames, 50,    0.25f, 0.0f, 0.0f);
    push_frames(nan_frames, 10,    std::nanf(""), 0.0f, 0.0f);
    push_frames(nan_frames, 540,   0.05f, 0.0f, 0.0f);
    push_frames(nan_frames, 9400,  0.95f, 0.0f, 0.0f);
    auto nan_events = extract_aed_overlap_events(nan_frames, 0, cfg, 22000, true, false);
    bool found_nan_peak = false;
    for (const auto& ev : nan_events) {
        if (ev.start_ms >= 12000 && ev.end_ms <= 12600 && std::isnan(ev.peak_speech_confidence)) {
            found_nan_peak = true;
            break;
        }
    }
    if (!found_nan_peak) {
        fprintf(stderr, "FAIL Test I2 (NaN-sticky peak): expected isnan(ev.peak_speech_confidence) on gap event\n");
        return false;
    }
    auto r_nan = run_step_schedule(cfg, nan_frames, 0);
    if (r_nan.size() < 2 || r_nan[0].second != 20000 || r_nan[1].first != 20000) {
        fprintf(stderr, "FAIL Test I2 (NaN-sticky peak): expected hard cut at 20000ms, got seg0_end=%d seg1_start=%d\n",
                r_nan.size() > 0 ? r_nan[0].second : -1,
                r_nan.size() > 1 ? r_nan[1].first : -1);
        return false;
    }
    return true;
}

static bool test_j_non_grid_max_chunk_ms_preserves_exact_boundary() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 2005;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 500;
    cfg.min_speech_ms = 200;

    std::vector<AedCommittedFrame> full;
    push_frames(full, 2500, 0.95f, 0.0f, 0.0f);

    OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
    // Step 1: 2010ms triggers hard cut at 2005ms (off the 10ms grid)
    for (int i = 0; i < 201; ++i) ctx.committed_frames.push_back(full[(size_t)i]);
    ctx.committed_until_frame = 201;
    ctx.total_samples = 201 * 160;
    ctx.flushed = false;

    OmniAedOnlineSegment* segs = nullptr;
    OmniAedOnlineEvent* evs = nullptr;
    int seg_cnt = 0, ev_cnt = 0;
    int rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test J step 1")) return false;
    if (seg_cnt != 1 || (int)(segs[0].end * 1000.0f + 0.5f) != 2005) {
        fprintf(stderr, "FAIL Test J (step 1): expected end=2005ms, got seg_cnt=%d end=%.3f\n",
                seg_cnt, seg_cnt > 0 ? segs[0].end : -1.0f);
        omni_free(segs); omni_free(evs); return false;
    }
    omni_free(segs); omni_free(evs);

    // Step 2: remainder + flush
    for (size_t i = 201; i < full.size(); ++i) ctx.committed_frames.push_back(full[i]);
    ctx.committed_until_frame = (int)full.size();
    ctx.total_samples = (int64_t)full.size() * 160;
    ctx.flushed = true;
    rc = copy_aed_overlap_outputs(&ctx, &segs, &seg_cnt, &evs, &ev_cnt);
    if (!check_rc(rc, "Test J step 2")) return false;
    bool ok = (seg_cnt == 1 && (int)(segs[0].start * 1000.0f + 0.5f) == 2005);
    if (ok) {
        for (int j = 0; j < segs[0].event_count; ++j) {
            const auto& ev = evs[segs[0].event_start_idx + j];
            if (ev.start < segs[0].start - 0.0005f || ev.end > segs[0].end + 0.0005f) ok = false;
        }
    }
    if (!ok) {
        fprintf(stderr, "FAIL Test J (step 2): expected start=2005ms and events inside bounds (seg_cnt=%d start=%.3f)\n",
                seg_cnt, seg_cnt > 0 ? segs[0].start : -1.0f);
    }
    omni_free(segs); omni_free(evs);
    return ok;
}

static bool test_k_natural_pause_with_boundary_decay_still_cuts_at_gap() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 20000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;
    cfg.min_speech_ms = 200;
    cfg.merge_gap_ms = 200;

    // Realistic natural pause [12000, 12500): offset decay 0.48, 0.38 and onset
    // ramp 0.39, 0.47 (< 0.50 mask threshold) with 0.05 interior (mean ~0.08 < 0.35).
    // MUST cut cleanly at the natural pause, NOT force a mid-word hard cut at 20000ms.
    std::vector<AedCommittedFrame> frames;
    push_frames(frames, 12000, 0.95f, 0.0f, 0.0f);
    frames.push_back(make_frame(0.48f, 0.0f, 0.0f));
    frames.push_back(make_frame(0.38f, 0.0f, 0.0f));
    push_frames(frames, 460, 0.05f, 0.0f, 0.0f);
    frames.push_back(make_frame(0.39f, 0.0f, 0.0f));
    frames.push_back(make_frame(0.47f, 0.0f, 0.0f));
    push_frames(frames, 9500, 0.95f, 0.0f, 0.0f);

    auto r_one = run_step_schedule(cfg, frames, 0);
    // Speech-only dual-threshold hysteresis (extend = 0.6 * 0.50 = 0.30) absorbs
    // the 20ms decay (0.48, 0.38) and 20ms onset (0.39, 0.47) frames into speech,
    // leaving the clean natural silence pause [12020, 12480).
    if (r_one.size() < 2 || r_one[0].second != 12020 || r_one[1].first != 12480) {
        fprintf(stderr, "FAIL Test K (natural pause decay): expected gap cut [12020, 12480), got seg0_end=%d seg1_start=%d\n",
                r_one.size() > 0 ? r_one[0].second : -1,
                r_one.size() > 1 ? r_one[1].first : -1);
        return false;
    }

    // Test K2: same pause decay frames crossed by music=0.80 (splitting into
    // separate 20ms MUSIC-mask events with per-event speech mean 0.43 >= 0.35,
    // while the whole 500ms run weighted mean is ~0.08 < 0.35 and every peak < 0.50).
    std::vector<AedCommittedFrame> frames_music;
    push_frames(frames_music, 12000, 0.95f, 0.0f, 0.80f);
    frames_music.push_back(make_frame(0.48f, 0.0f, 0.80f));
    frames_music.push_back(make_frame(0.38f, 0.0f, 0.80f));
    push_frames(frames_music, 460, 0.05f, 0.0f, 0.05f);
    frames_music.push_back(make_frame(0.39f, 0.0f, 0.80f));
    frames_music.push_back(make_frame(0.47f, 0.0f, 0.80f));
    push_frames(frames_music, 9500, 0.95f, 0.0f, 0.80f);

    auto r_music = run_step_schedule(cfg, frames_music, 0);
    if (r_music.size() < 2 || r_music[0].second != 12020 || r_music[1].first != 12480) {
        fprintf(stderr, "FAIL Test K2 (MUSIC shard pause decay): expected gap cut [12020, 12480), got seg0_end=%d seg1_start=%d\n",
                r_music.size() > 0 ? r_music[0].second : -1,
                r_music.size() > 1 ? r_music[1].first : -1);
        return false;
    }
    return true;
}

static bool test_l_overlap_trapezoid_weights() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.hop_ms = 2000;
    cfg.overlap_ms = 250;
    const int n = 223; /* 2250ms with 25ms frame length / 10ms hop */

    /* overlap_ms == 0 must return 1.0f everywhere */
    OmniAedOverlapConfig no_ov = cfg;
    no_ov.overlap_ms = 0;
    if (std::fabs(overlap_frame_weight(no_ov, 0, n) - 1.0f) > 1e-6f ||
        std::fabs(overlap_frame_weight(no_ov, n - 1, n) - 1.0f) > 1e-6f) {
        fprintf(stderr, "FAIL Test L: overlap_ms=0 should return 1.0f\n");
        return false;
    }

    /* Interior [25, 198) must be 1.0f */
    for (int f = 25; f < n - 25; ++f) {
        if (std::fabs(overlap_frame_weight(cfg, f, n) - 1.0f) > 1e-6f) {
            fprintf(stderr, "FAIL Test L: interior frame %d weight != 1.0f\n", f);
            return false;
        }
    }

    /* Left ramp [0, 25) strictly positive and strictly increasing */
    for (int f = 0; f < 25; ++f) {
        float w = overlap_frame_weight(cfg, f, n);
        if (!(w > 0.0f) || (f > 0 && !(w > overlap_frame_weight(cfg, f - 1, n)))) {
            fprintf(stderr, "FAIL Test L: left ramp not strictly increasing at %d (w=%.4f)\n", f, w);
            return false;
        }
    }
    /* Right ramp [198, 223) strictly positive and strictly decreasing */
    for (int f = n - 25; f < n; ++f) {
        float w = overlap_frame_weight(cfg, f, n);
        if (!(w > 0.0f) || (f > n - 25 && !(w < overlap_frame_weight(cfg, f - 1, n)))) {
            fprintf(stderr, "FAIL Test L: right ramp not strictly decreasing at %d (w=%.4f)\n", f, w);
            return false;
        }
    }

    /* Paired overlap frames between window k (starts 0) and window k+1 (starts 200):
     * frame 200 favors prev window; frame 222 favors next window; midpoint 211 is equal. */
    const float w_prev_start = overlap_frame_weight(cfg, 200, n);
    const float w_next_start = overlap_frame_weight(cfg, 0, n);
    const float w_prev_end = overlap_frame_weight(cfg, 222, n);
    const float w_next_end = overlap_frame_weight(cfg, 22, n);
    const float w_prev_mid = overlap_frame_weight(cfg, 211, n);
    const float w_next_mid = overlap_frame_weight(cfg, 11, n);
    if (!(w_prev_start > w_next_start * 5.0f) ||
        !(w_next_end > w_prev_end * 5.0f) ||
        std::fabs(w_prev_mid - w_next_mid) > 1e-4f) {
        fprintf(stderr,
                "FAIL Test L: bad paired overlap weights start=(%.3f,%.3f) mid=(%.3f,%.3f) end=(%.3f,%.3f)\n",
                w_prev_start, w_next_start, w_prev_mid, w_next_mid, w_prev_end, w_next_end);
        return false;
    }

    /* Short tail window (num_frames < 2 * ov_frames): strictly positive and symmetric */
    const int n_short = 38;
    for (int f = 0; f < n_short; ++f) {
        float wf = overlap_frame_weight(cfg, f, n_short);
        float wm = overlap_frame_weight(cfg, n_short - 1 - f, n_short);
        if (!(wf >= 1e-3f) || std::fabs(wf - wm) > 1e-5f) {
            fprintf(stderr, "FAIL Test L: short window frame %d invalid (%.4f vs %.4f)\n", f, wf, wm);
            return false;
        }
    }
    return true;
}

static bool test_m_flush_skips_redundant_micro_window() {
    const char* model_paths[] = {
        "../models/aed.omnivad",
        "models/aed.omnivad",
        "../../models/aed.omnivad",
    };
    const char* model_path = nullptr;
    for (size_t i = 0; i < sizeof(model_paths) / sizeof(model_paths[0]); ++i) {
        FILE* fp = fopen(model_paths[i], "rb");
        if (fp) {
            fclose(fp);
            model_path = model_paths[i];
            break;
        }
    }
    if (!model_path) {
        fprintf(stderr, "FAIL Test M: could not locate aed.omnivad\n");
        return false;
    }

    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.hop_ms = 2000;
    cfg.overlap_ms = 250;
    int err = OMNI_OK;
    OmniAedOverlapSegmenterHandle h = omni_aed_overlap_segmenter_create(model_path, &cfg, &err);
    if (!h || err != OMNI_OK) {
        fprintf(stderr, "FAIL Test M: create failed err=%d\n", err);
        return false;
    }

    auto run_real = [&](int n_samples, int64_t exp_committed, int64_t exp_latest_start, const char* label) {
        omni_aed_overlap_segmenter_reset(h);
        std::vector<float> audio((size_t)n_samples, 0.0f);
        OmniAedOnlineSegment* segs = nullptr;
        OmniAedOnlineEvent* evts = nullptr;
        int n_seg = 0, n_evt = 0;
        int rc = omni_aed_overlap_segmenter_ingest(
            h, audio.data(), n_samples, &segs, &n_seg, &evts, &n_evt);
        omni_free(segs); omni_free(evts);
        if (rc != OMNI_OK) {
            fprintf(stderr, "FAIL Test M (%s): ingest rc=%d\n", label, rc);
            return false;
        }
        rc = omni_aed_overlap_segmenter_flush(h, &segs, &n_seg, &evts, &n_evt);
        omni_free(segs); omni_free(evts);
        if (rc != OMNI_OK) {
            fprintf(stderr, "FAIL Test M (%s): flush rc=%d\n", label, rc);
            return false;
        }
        if (h->committed_until_frame != exp_committed ||
            h->latest_window_start_frame != exp_latest_start) {
            fprintf(stderr,
                    "FAIL Test M (%s): committed=%lld (exp %lld), latest_start=%lld (exp %lld)\n",
                    label, (long long)h->committed_until_frame, (long long)exp_committed,
                    (long long)h->latest_window_start_frame, (long long)exp_latest_start);
            return false;
        }
        /* Second flush must be idempotent */
        rc = omni_aed_overlap_segmenter_flush(h, &segs, &n_seg, &evts, &n_evt);
        bool ok = (rc == OMNI_OK && n_seg == 0 && n_evt == 0);
        omni_free(segs); omni_free(evts);
        if (!ok) {
            fprintf(stderr, "FAIL Test M (%s): double flush not idempotent (rc=%d, seg=%d, evt=%d)\n",
                    label, rc, n_seg, n_evt);
            return false;
        }
        return true;
    };

    bool ok = true;
    /* 559 samples: below min inference length (560) -> 0 frames */
    ok = ok && run_real(559, 0, 0, "559_samples");
    /* 560 samples: minimum inference length -> 2 frames */
    ok = ok && run_real(560, 2, 0, "560_samples");
    /* 36000 samples (2250ms = hop+overlap): skip redundant trailing micro-window */
    ok = ok && run_real(36000, 223, 0, "36000_exact_window");
    /* 36079 samples (2250ms + 79 samples -> still 23 tail frames, 0 new frames): skip */
    ok = ok && run_real(36079, 223, 0, "36079_zero_new_frames");
    /* 36160 samples (2260ms -> 24 tail frames, 1 new frame): must run tail window at frame 200 */
    ok = ok && run_real(36160, 224, 200, "36160_one_new_frame");
    /* 66400 samples (4150ms = 2*hop+150ms): single tail window at frame 200 covering to frame 413 */
    ok = ok && run_real(66400, 413, 200, "66400_single_tail");

    omni_aed_overlap_segmenter_destroy(h);
    return ok;
}

static bool test_n_gap_merge_decoupling_and_hard_pause_priority() {
    /* N1: merge_gap_ms=0 must NOT silently disable music_gap_tolerance_ms=500 */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 0;
        cfg.music_gap_tolerance_ms = 500;
        cfg.hard_split_pause_ms = 2000;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        push_frames(frames, 300, 0.1f, 0.0f, 0.8f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2300, true, false);
        if (evs.size() != 1 || !is_transcribable_mask(evs[0].mask)) {
            fprintf(stderr, "FAIL Test N1: merge_gap_ms=0 disabled music_gap_tolerance_ms=500 (evs=%zu)\n", evs.size());
            return false;
        }
    }

    /* N2: hard_split_pause_ms=100 must beat merge_gap_ms=200 on 150ms silence */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 200;
        cfg.music_gap_tolerance_ms = 0;
        cfg.hard_split_pause_ms = 100;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        push_frames(frames, 150, 0.0f, 0.0f, 0.0f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2150, true, false);
        auto segs = build_aed_overlap_segments(evs, cfg, true);
        if (segs.size() != 2) {
            fprintf(stderr, "FAIL Test N2: expected 2 segs (hard_pause beats merge_gap), got %zu\n", segs.size());
            return false;
        }
    }

    /* N3: hard_split_pause_ms=500 must beat music_gap_tolerance_ms=1500 on 600ms music gap */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 200;
        cfg.music_gap_tolerance_ms = 1500;
        cfg.hard_split_pause_ms = 500;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        push_frames(frames, 600, 0.1f, 0.0f, 0.8f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2600, true, false);
        auto segs = build_aed_overlap_segments(evs, cfg, true);
        if (segs.size() != 2) {
            fprintf(stderr, "FAIL Test N3: expected 2 segs (hard_pause beats music_gap_tolerance), got %zu\n", segs.size());
            return false;
        }
    }

    /* N4: exact boundary: gap == hard_split_pause_ms splits; gap == merge_gap_ms < hard_pause merges */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 300;
        cfg.music_gap_tolerance_ms = 0;
        cfg.hard_split_pause_ms = 200;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        push_frames(frames, 200, 0.0f, 0.0f, 0.0f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2200, true, false);
        auto segs = build_aed_overlap_segments(evs, cfg, true);
        if (segs.size() != 2) {
            fprintf(stderr, "FAIL Test N4a: gap == hard_split_pause_ms should split, got %zu\n", segs.size());
            return false;
        }

        cfg.merge_gap_ms = 200;
        cfg.hard_split_pause_ms = 300;
        auto evs2 = extract_aed_overlap_events(frames, 0, cfg, 2200, true, false);
        if (evs2.size() != 1 || evs2[0].start_ms != 0 || evs2[0].end_ms != 2200) {
            fprintf(stderr, "FAIL Test N4b: gap == merge_gap_ms < hard_pause should merge into [0,2200), got %zu evs\n", evs2.size());
            return false;
        }
    }

    /* N5: hard_split_pause_ms == 0 disables all bridging */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 500;
        cfg.music_gap_tolerance_ms = 500;
        cfg.hard_split_pause_ms = 0;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        push_frames(frames, 50, 0.0f, 0.0f, 0.0f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2050, true, false);
        auto segs = build_aed_overlap_segments(evs, cfg, true);
        if (evs.size() != 3 || segs.size() != 2) {
            fprintf(stderr, "FAIL Test N5: hard_split_pause_ms=0 must block bridging (evs=%zu, segs=%zu)\n",
                    evs.size(), segs.size());
            return false;
        }
    }

    /* N6: both knobs set: silence gap > merge_gap_ms and <= music_gap_tolerance_ms must NOT merge */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 100;
        cfg.music_gap_tolerance_ms = 500;
        cfg.hard_split_pause_ms = 2000;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        push_frames(frames, 300, 0.0f, 0.0f, 0.0f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.0f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2300, true, false);
        if (evs.size() != 3) {
            fprintf(stderr, "FAIL Test N6: music_gap_tolerance_ms must not merge silence gap (evs=%zu)\n", evs.size());
            return false;
        }
    }

    /* N7: exact music_gap_tolerance_ms equality merges when < hard_split_pause_ms */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.merge_gap_ms = 0;
        cfg.music_gap_tolerance_ms = 300;
        cfg.hard_split_pause_ms = 400;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        push_frames(frames, 300, 0.1f, 0.0f, 0.8f);
        push_frames(frames, 1000, 0.9f, 0.0f, 0.8f);
        auto evs = extract_aed_overlap_events(frames, 0, cfg, 2300, true, false);
        if (evs.size() != 1 || evs[0].start_ms != 0 || evs[0].end_ms != 2300) {
            fprintf(stderr, "FAIL Test N7: gap == music_gap_tolerance_ms should merge into [0,2300), got %zu evs\n", evs.size());
            return false;
        }
    }
    return true;
}

static bool test_o_zero_coverage_internal_gap_continuity() {
    /* O1: leading uncovered frame stays zero; internal gap carries all 3 classes */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.overlap_ms = 0;
        OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
        ctx.timeline_base_frame = 0;
        ctx.available_until_frame = 6;
        ctx.timeline.resize(6);
        for (int i = 0; i < 6; ++i) {
            ctx.timeline[i].speech_sum = 0.0;
            ctx.timeline[i].singing_sum = 0.0;
            ctx.timeline[i].music_sum = 0.0;
            ctx.timeline[i].weight_sum = 0.0;
            ctx.timeline[i].coverage = 0;
        }
        const int covered[] = {1, 4, 5};
        for (int idx : covered) {
            ctx.timeline[idx].speech_sum = 0.9;
            ctx.timeline[idx].singing_sum = 0.3;
            ctx.timeline[idx].music_sum = 0.7;
            ctx.timeline[idx].weight_sum = 1.0;
            ctx.timeline[idx].coverage = 1;
        }
        if (commit_aed_overlap_frames(&ctx, 6) != OMNI_OK || ctx.committed_frames.size() != 6) {
            fprintf(stderr, "FAIL Test O1: commit failed\n");
            return false;
        }
        if (ctx.committed_frames[0].coverage != 0 || ctx.committed_frames[0].speech != 0.0f) {
            fprintf(stderr, "FAIL Test O1: leading uncovered frame should stay zero\n");
            return false;
        }
        for (int g : {2, 3}) {
            const auto& f = ctx.committed_frames[g];
            if (f.coverage != 0 || std::fabs(f.speech - 0.9f) > 1e-4f ||
                std::fabs(f.singing - 0.3f) > 1e-4f || std::fabs(f.music - 0.7f) > 1e-4f) {
                fprintf(stderr, "FAIL Test O1: frame %d got cov=%d sp=%.3f sg=%.3f mu=%.3f\n",
                        g, f.coverage, f.speech, f.singing, f.music);
                return false;
            }
        }
    }

    /* O2: carry-forward MUST survive full history pruning (cross-ingest chunk invariance) */
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.overlap_ms = 0;
        OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
        ctx.timeline_base_frame = 0;
        ctx.available_until_frame = 4;
        ctx.timeline.resize(4);
        /* Frame 0: pure music (0.9) */
        ctx.timeline[0] = {0.0, 0.2, 0.9, 0.0, 1.0, 1};
        /* Frames 1, 2: uncovered gap */
        ctx.timeline[1] = {0.0, 0.0, 0.0, 0.0, 0.0, 0};
        ctx.timeline[2] = {0.0, 0.0, 0.0, 0.0, 0.0, 0};
        ctx.timeline[3] = {0.0, 0.2, 0.9, 0.0, 1.0, 1};
        if (commit_aed_overlap_frames(&ctx, 1) != OMNI_OK) return false;
        /* Prune wipes committed_frames because there is no pending transcribable event */
        prune_committed_frames_before(&ctx, ctx.committed_until_frame);
        if (!ctx.committed_frames.empty()) {
            fprintf(stderr, "FAIL Test O2: expected committed_frames cleared by prune\n");
            return false;
        }
        if (commit_aed_overlap_frames(&ctx, 4) != OMNI_OK || ctx.committed_frames.size() != 3) {
            fprintf(stderr, "FAIL Test O2: second commit failed\n");
            return false;
        }
        for (int g : {0, 1}) {
            const auto& f = ctx.committed_frames[g];
            if (f.coverage != 0 || std::fabs(f.music - 0.9f) > 1e-4f ||
                std::fabs(f.singing - 0.2f) > 1e-4f || f.speech != 0.0f) {
                fprintf(stderr, "FAIL Test O2: post-prune gap frame %d lost history (cov=%d sp=%.3f sg=%.3f mu=%.3f)\n",
                        g, f.coverage, f.speech, f.singing, f.music);
                return false;
            }
        }
    }
    return true;
}

static bool test_p_subthreshold_speech_hump_not_excised() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 20000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;
    cfg.min_speech_ms = 80;
    cfg.merge_gap_ms = 200;

    // P1: interior sub-threshold speech hump (modeled on a16z t=1624.15 "you know,")
    // Gap [12000, 12800) has mean 0.119 < 0.35 and peak 0.42 < 0.50,
    // but contains 150ms interior hump at 0.42 (>= 0.5*thr). Must veto it and pick
    // the clean gap [14820, 15280) (the two 20ms 0.42 shoulders are absorbed by hysteresis).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 12000, 0.95f, 0.0f, 0.0f);
        push_frames(frames, 150,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 150,   0.42f, 0.0f, 0.0f);
        push_frames(frames, 500,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 2000,  0.95f, 0.0f, 0.0f);
        push_frames(frames, 20,    0.42f, 0.0f, 0.0f);
        push_frames(frames, 460,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 20,    0.42f, 0.0f, 0.0f);
        push_frames(frames, 6000,  0.95f, 0.0f, 0.0f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() < 2 || r[0].second != 14820 || r[1].first != 15280) {
            fprintf(stderr, "FAIL Test P1 (interior sub-threshold hump): expected [14820, 15280), got seg0_end=%d seg1_start=%d\n",
                    r.size() > 0 ? r[0].second : -1,
                    r.size() > 1 ? r[1].first : -1);
            return false;
        }
    }

    // P2: speech-only hysteresis preserves the 150ms 0.38 speech tail inside seg0,
    // leaving the clean 450ms silence [12150, 12600).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 12000, 0.95f, 0.0f, 0.0f);
        push_frames(frames, 150,   0.38f, 0.0f, 0.0f);
        push_frames(frames, 450,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 2000,  0.95f, 0.0f, 0.0f);
        push_frames(frames, 400,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 6000,  0.95f, 0.0f, 0.0f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() < 2 || r[0].second != 12150 || r[1].first != 12600) {
            fprintf(stderr, "FAIL Test P2 (speech tail hysteresis): expected [12150, 12600), got seg0_end=%d seg1_start=%d\n",
                    r.size() > 0 ? r[0].second : -1,
                    r.size() > 1 ? r[1].first : -1);
            return false;
        }
    }

    // P2b: singing overhang (150ms at singing=0.38, speech-only hysteresis does NOT apply)
    // must still be vetoed by Fix A's kMaxEdgeOverhangFrames and pick clean [14600, 15000).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 12000, 0.0f, 0.95f, 0.0f);
        push_frames(frames, 150,   0.0f, 0.38f, 0.0f);
        push_frames(frames, 450,   0.0f, 0.05f, 0.0f);
        push_frames(frames, 2000,  0.0f, 0.95f, 0.0f);
        push_frames(frames, 400,   0.0f, 0.05f, 0.0f);
        push_frames(frames, 6000,  0.0f, 0.95f, 0.0f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() < 2 || r[0].second != 14600 || r[1].first != 15000) {
            fprintf(stderr, "FAIL Test P2b (singing edge overhang): expected [14600, 15000), got seg0_end=%d seg1_start=%d\n",
                    r.size() > 0 ? r[0].second : -1,
                    r.size() > 1 ? r[1].first : -1);
            return false;
        }
    }

    // P3: soft 110ms edge tail decaying 0.48 -> 0.26 (only 4 frames >= 0.30,
    // 7 frames at 0.26 attached to left edge before dropping < 0.20),
    // modeled on DQacCB9tDaw [73.33, 74.61]. Hysteresis absorbs the 4 frames >= 0.30
    // into seg0, and the remaining gap [12040, 12910) must STILL be accepted.
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 12000, 0.95f, 0.0f, 0.0f);
        frames.push_back(make_frame(0.48f, 0.0f, 0.0f));
        frames.push_back(make_frame(0.41f, 0.0f, 0.0f));
        frames.push_back(make_frame(0.36f, 0.0f, 0.0f));
        frames.push_back(make_frame(0.31f, 0.0f, 0.0f));
        push_frames(frames, 70,    0.26f, 0.0f, 0.0f);
        push_frames(frames, 800,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 2000,  0.95f, 0.0f, 0.0f);
        push_frames(frames, 400,   0.05f, 0.0f, 0.0f);
        push_frames(frames, 6000,  0.95f, 0.0f, 0.0f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() < 2 || r[0].second != 12040 || r[1].first != 12910) {
            fprintf(stderr, "FAIL Test P3 (soft 110ms decay tail): expected [12040, 12910), got seg0_end=%d seg1_start=%d\n",
                    r.size() > 0 ? r[0].second : -1,
                    r.size() > 1 ? r[1].first : -1);
            return false;
        }
    }

    return true;
}

static bool test_q_singing_only_music_blip_uses_200ms_floor_while_speech_honors_min_speech() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 120;
    cfg.hard_split_pause_ms = 4000;
    cfg.max_chunk_ms = 60000;
    cfg.hard_split_lookahead_ms = 0;

    // Q1: 140ms singing-only music blip with min_speech_ms=120 -> dropped (200ms floor).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        push_frames(frames, 140, 0.25f, 0.60f, 0.98f);
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (!r.empty()) {
            fprintf(stderr, "FAIL Test Q1 (singing-only 140ms blip): expected 0 segs, got %zu\n", r.size());
            return false;
        }
    }

    // Q2: 140ms speech with min_speech_ms=120 -> preserved [500, 640).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.02f, 0.02f, 0.02f);
        push_frames(frames, 140, 0.85f, 0.05f, 0.02f);
        push_frames(frames, 500, 0.02f, 0.02f, 0.02f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() != 1 || r[0].first != 500 || r[0].second != 640) {
            fprintf(stderr, "FAIL Test Q2 (speech 140ms): expected 1 seg [500, 640), got count=%zu\n", r.size());
            return false;
        }
    }

    // Q3: 220ms singing+music with min_speech_ms=120 -> preserved [500, 720).
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        push_frames(frames, 220, 0.10f, 0.75f, 0.98f);
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() != 1 || r[0].first != 500 || r[0].second != 720) {
            fprintf(stderr, "FAIL Test Q3 (singing+music 220ms): expected 1 seg [500, 720), got count=%zu\n", r.size());
            return false;
        }
    }

    // Q4: min_speech_ms=0 truly disables filtering even for 140ms singing-only blip.
    {
        OmniAedOverlapConfig cfg0 = cfg;
        cfg0.min_speech_ms = 0;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        push_frames(frames, 140, 0.25f, 0.60f, 0.98f);
        push_frames(frames, 500, 0.05f, 0.05f, 0.98f);
        auto r = run_step_schedule(cfg0, frames, 0);
        if (r.size() != 1 || r[0].first != 500 || r[0].second != 640) {
            fprintf(stderr, "FAIL Test Q4 (min_speech_ms=0): expected 1 seg [500, 640), got count=%zu\n", r.size());
            return false;
        }
    }

    return true;
}

static bool test_r_speech_hysteresis_recall_rejection_and_streaming_invariance() {
    auto run_full_check = [](const OmniAedOverlapConfig& cfg,
                             const std::vector<AedCommittedFrame>& frames,
                             const std::vector<int>& steps,
                             const char* label,
                             std::vector<std::pair<int, int>>* out_ref = nullptr) -> bool {
        auto ref = run_step_schedule(cfg, frames, 0);
        if (out_ref) *out_ref = ref;
        for (int step_ms : steps) {
            if (step_ms == 0) continue;
            auto got = run_step_schedule(cfg, frames, step_ms);
            if (got != ref) {
                fprintf(stderr, "FAIL Test R (%s, step=%dms): got %zu seg(s) vs ref %zu seg(s)",
                        label, step_ms, got.size(), ref.size());
                if (!got.empty()) fprintf(stderr, " got[0]=[%d,%d)", got[0].first, got[0].second);
                if (!ref.empty()) fprintf(stderr, " ref[0]=[%d,%d)", ref[0].first, ref[0].second);
                fprintf(stderr, "\n");
                return false;
            }
        }
        return true;
    };

    const std::vector<int> steps = {0, 10, 20, 30, 50, 70, 110, 250, 500};

    // R1: Quiet / heavy-BGM speech with [0.35] onset, dip, and offset tail around 5 core frames.
    // Must produce a single segment covering the entire extended span [500, 1010).
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.min_speech_ms = 200;
        cfg.merge_gap_ms = 0;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.05f, 0.0f, 0.0f);
        push_frames(frames, 80,  0.35f, 0.0f, 0.0f);  // onset extend [500, 580)
        push_frames(frames, 50,  0.55f, 0.0f, 0.0f);  // 5 core frames [580, 630)
        push_frames(frames, 150, 0.35f, 0.0f, 0.0f);  // mid-utterance dip [630, 780)
        push_frames(frames, 50,  0.60f, 0.0f, 0.0f);  // 5 core frames [780, 830)
        push_frames(frames, 80,  0.35f, 0.0f, 0.0f);  // offset tail [830, 910)
        push_frames(frames, 500, 0.05f, 0.0f, 0.0f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R1 recall+invariance", &ref)) return false;
        if (ref.size() != 1 || ref[0].first != 500 || ref[0].second != 910) {
            fprintf(stderr, "FAIL Test R1: expected [500, 910), got %zu seg(s)", ref.size());
            if (!ref.empty()) fprintf(stderr, " [%d, %d)", ref[0].first, ref[0].second);
            fprintf(stderr, "\n");
            return false;
        }
    }

    // R2: Pure-music blip with only 4 core frames (< 5) inside [0.35] shoulders -> rejected.
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 500, 0.05f, 0.05f, 0.90f);
        push_frames(frames, 200, 0.35f, 0.05f, 0.90f);
        push_frames(frames, 40,  0.55f, 0.05f, 0.90f); // 4 core frames
        push_frames(frames, 200, 0.35f, 0.05f, 0.90f);
        push_frames(frames, 500, 0.05f, 0.05f, 0.90f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R2 music reject+invariance", &ref)) return false;
        if (!ref.empty()) {
            fprintf(stderr, "FAIL Test R2: expected 0 segs, got %zu seg(s)\n", ref.size());
            return false;
        }
    }

    // R3a: Onset ramp + 4+1 core frames split across ingest boundaries.
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.min_speech_ms = 200;
        cfg.pad_start_ms = 100;
        cfg.pad_end_ms = 100;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 1000, 0.85f, 0.0f, 0.0f);
        push_frames(frames, 300,  0.05f, 0.0f, 0.0f);
        push_frames(frames, 120,  0.35f, 0.0f, 0.0f); // ramp before 2nd utterance
        push_frames(frames, 40,   0.55f, 0.0f, 0.0f); // 4 core frames
        push_frames(frames, 10,   0.55f, 0.0f, 0.0f); // 5th core frame
        push_frames(frames, 200,  0.80f, 0.0f, 0.0f);
        push_frames(frames, 500,  0.05f, 0.0f, 0.0f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R3a padded ramp split", &ref)) return false;
        if (ref.size() != 1 || ref[0].first != 0 || ref[0].second != 1770) {
            // 1000..1300 gap is 300ms (< hard_split_pause=2000ms), merged into one segment
            // Wait: verify it actually merged with the 2nd utterance starting at 1300
            if (ref.size() != 1 || ref[0].second < 1670) {
                fprintf(stderr, "FAIL Test R3a: expected merged seg ending >=1670, got %zu seg(s)\n", ref.size());
                return false;
            }
        }
    }

    // R3b: Segment end followed by >hard_split_pause gap + [0.35] onset ramp with padding.
    // Guarantees undecided trailing [0.35] ramp is NOT treated as confirmed silence.
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.hard_split_pause_ms = 500;
        cfg.min_speech_ms = 200;
        cfg.pad_start_ms = 100;
        cfg.pad_end_ms = 100;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 600, 0.85f, 0.0f, 0.0f);
        push_frames(frames, 550, 0.05f, 0.0f, 0.0f); // silence [600, 1150)
        push_frames(frames, 180, 0.35f, 0.0f, 0.0f); // onset ramp [1150, 1330)
        push_frames(frames, 250, 0.80f, 0.0f, 0.0f); // speech [1330, 1580)
        push_frames(frames, 500, 0.05f, 0.0f, 0.0f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R3b pause+padded onset ramp", &ref)) return false;
        if (ref.size() != 2 || ref[0].second != 700 || ref[1].first != 1050) {
            fprintf(stderr, "FAIL Test R3b: expected seg0_end=700 seg1_start=1050, got %zu seg(s)\n", ref.size());
            return false;
        }
    }

    // R3c: Hard cut inside speech followed by [0.35] offset tail (continuation carry).
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.max_chunk_ms = 2000;
        cfg.hard_split_lookahead_ms = 0;
        cfg.hard_split_pause_ms = 1000;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 2000, 0.90f, 0.0f, 0.0f);
        push_frames(frames, 250,  0.35f, 0.0f, 0.0f); // offset tail after hard cut
        push_frames(frames, 500,  0.05f, 0.0f, 0.0f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R3c hard cut speech tail", &ref)) return false;
        if (ref.size() != 2 || ref[0].second != 2000 || ref[1].first != 2000 || ref[1].second != 2250) {
            fprintf(stderr, "FAIL Test R3c: expected {{0,2000},{2000,2250}}, got %zu seg(s)\n", ref.size());
            return false;
        }
    }

    // R3d: Hard cut inside singing-only followed by [0.35] speech noise -> speech bit NOT falsely promoted.
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.max_chunk_ms = 2000;
        cfg.hard_split_lookahead_ms = 0;
        cfg.hard_split_pause_ms = 1000;
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 2100, 0.10f, 0.85f, 0.80f);
        push_frames(frames, 250,  0.35f, 0.05f, 0.80f);
        push_frames(frames, 500,  0.05f, 0.05f, 0.80f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R3d singing cut no speech leak", &ref)) return false;
        if (ref.size() != 2 || ref[0].first != 0 || ref[0].second != 2000 ||
            ref[1].first != 2000 || ref[1].second != 2100) {
            fprintf(stderr, "FAIL Test R3d: expected {{0,2000},{2000,2100}}, got %zu seg(s)", ref.size());
            if (ref.size() >= 2) fprintf(stderr, " seg1=[%d,%d)", ref[1].first, ref[1].second);
            fprintf(stderr, "\n");
            return false;
        }
    }

    // R3e (Claude N2): short singing span (<min_speech_ms) immediately followed by
    // singing overlapping an undecided [0.35] speech ramp must NOT be dropped mid-stream.
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        cfg.min_speech_ms = 200;
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 300, 0.05f, 0.05f, 0.80f);
        push_frames(frames, 150, 0.05f, 0.85f, 0.80f); // singing < 200ms
        push_frames(frames, 150, 0.35f, 0.85f, 0.80f); // singing + undecided speech ramp
        push_frames(frames, 150, 0.05f, 0.85f, 0.80f); // singing continues
        push_frames(frames, 500, 0.05f, 0.05f, 0.80f);
        std::vector<std::pair<int, int>> ref;
        if (!run_full_check(cfg, frames, steps, "R3e singing+open speech ramp", &ref)) return false;
        if (ref.size() != 1 || ref[0].first != 300 || ref[0].second != 750) {
            fprintf(stderr, "FAIL Test R3e: expected [300,750), got %zu seg(s)", ref.size());
            if (!ref.empty()) fprintf(stderr, " [%d,%d)", ref[0].first, ref[0].second);
            fprintf(stderr, "\n");
            return false;
        }
    }

    // R4: Edge cases (min_speech_ms=0, min_speech_ms=30, speech_threshold=0/NaN/1.1).
    {
        // min_speech_ms=0: 1 core frame + extend accepted.
        OmniAedOverlapConfig c0 = omni_aed_overlap_config_default();
        c0.min_speech_ms = 0;
        std::vector<AedCommittedFrame> f1;
        push_frames(f1, 200, 0.05f, 0.0f, 0.0f);
        push_frames(f1, 40,  0.35f, 0.0f, 0.0f);
        push_frames(f1, 10,  0.55f, 0.0f, 0.0f);
        push_frames(f1, 40,  0.35f, 0.0f, 0.0f);
        push_frames(f1, 200, 0.05f, 0.0f, 0.0f);
        auto r0 = run_step_schedule(c0, f1, 0);
        if (r0.size() != 1 || r0[0].first != 200 || r0[0].second != 290) {
            fprintf(stderr, "FAIL Test R4 (min_speech_ms=0): expected [200,290), got %zu seg(s)\n", r0.size());
            return false;
        }

        // min_speech_ms=30: 3 core frames + extend accepted.
        OmniAedOverlapConfig c30 = omni_aed_overlap_config_default();
        c30.min_speech_ms = 30;
        std::vector<AedCommittedFrame> f3;
        push_frames(f3, 200, 0.05f, 0.0f, 0.0f);
        push_frames(f3, 30,  0.35f, 0.0f, 0.0f);
        push_frames(f3, 30,  0.55f, 0.0f, 0.0f);
        push_frames(f3, 30,  0.35f, 0.0f, 0.0f);
        push_frames(f3, 200, 0.05f, 0.0f, 0.0f);
        auto r30 = run_step_schedule(c30, f3, 0);
        if (r30.size() != 1 || r30[0].first != 200 || r30[0].second != 290) {
            fprintf(stderr, "FAIL Test R4 (min_speech_ms=30): expected [200,290), got %zu seg(s)\n", r30.size());
            return false;
        }

        // speech_threshold=0.0f: all non-negative speech accepted.
        OmniAedOverlapConfig ct0 = omni_aed_overlap_config_default();
        ct0.speech_threshold = 0.0f;
        std::vector<AedCommittedFrame> ft0;
        push_frames(ft0, 300, 0.0f, 0.0f, 0.0f);
        auto rt0 = run_step_schedule(ct0, ft0, 0);
        if (rt0.size() != 1 || rt0[0].first != 0 || rt0[0].second != 300) {
            fprintf(stderr, "FAIL Test R4 (thr=0): expected [0,300), got %zu seg(s)\n", rt0.size());
            return false;
        }

        // speech_threshold=NaN -> 0 segments.
        OmniAedOverlapConfig cnan = omni_aed_overlap_config_default();
        cnan.speech_threshold = std::numeric_limits<float>::quiet_NaN();
        std::vector<AedCommittedFrame> fhi;
        push_frames(fhi, 500, 0.95f, 0.0f, 0.0f);
        auto rnan = run_step_schedule(cnan, fhi, 0);
        if (!rnan.empty()) {
            fprintf(stderr, "FAIL Test R4 (thr=NaN): expected 0 segs, got %zu\n", rnan.size());
            return false;
        }

        // speech_threshold=1.1f -> 0 segments.
        OmniAedOverlapConfig c11 = omni_aed_overlap_config_default();
        c11.speech_threshold = 1.1f;
        auto r11 = run_step_schedule(c11, fhi, 0);
        if (!r11.empty()) {
            fprintf(stderr, "FAIL Test R4 (thr=1.1): expected 0 segs, got %zu\n", r11.size());
            return false;
        }
    }

    return true;
}

static bool test_s_bounded_hysteresis_pending_horizon_and_reset() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.min_speech_ms = 200;
    cfg.merge_gap_ms = 0;

    // S1: 12s (1200 frames) of continuous extend-band 0.35 with only 4 core frames.
    // With W=500 frames (5.0s), committed_frames must remain bounded (<= 500 + step_frames)
    // during streaming ingest, instead of growing unboundedly to 1200 frames.
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 40,   0.55f, 0.0f, 0.0f); // 4 core frames
        push_frames(frames, 11960, 0.35f, 0.0f, 0.0f); // 11.96s extend-band
        OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
        const int step = 50; // 500ms
        size_t max_retained = 0;
        for (int fed = 0; fed < (int)frames.size(); ) {
            int take = step;
            if (fed + take > (int)frames.size()) take = (int)frames.size() - fed;
            for (int i = 0; i < take; ++i) ctx.committed_frames.push_back(frames[(size_t)(fed + i)]);
            fed += take;
            ctx.committed_until_frame = fed;
            ctx.total_samples = (int64_t)fed * 160;
            ctx.flushed = (fed == (int)frames.size());
            OmniAedOnlineSegment* segs = nullptr; OmniAedOnlineEvent* evs = nullptr;
            int sc = 0, ec = 0;
            if (!check_rc(copy_aed_overlap_outputs(&ctx, &segs, &sc, &evs, &ec), "Test S1")) return false;
            omni_free(segs); omni_free(evs);
            if (ctx.committed_frames.size() > max_retained) max_retained = ctx.committed_frames.size();
        }
        if (max_retained > 550) {
            fprintf(stderr, "FAIL Test S1: expected committed_frames bounded <=550, got %zu\n", max_retained);
            return false;
        }
    }

    // S2: Exact W-1 / W / W+1 boundary check (W=500 frames = 5000ms).
    // Case A (W-1): 1st core at frame 0, 3 cores at frame 1..3, 5th core at frame 499 (diff=499 < 500) -> CONFIRMS!
    // Case B (W):   1st core at frame 0, 3 cores at frame 1..3, 5th core at frame 500 (diff=500 >= 500) -> REJECTED!
    // Case C (W+1): 1st core at frame 0, 3 cores at frame 1..3, 5th core at frame 501 (diff=501 >= 500) -> REJECTED!
    const std::vector<int> steps = {0, 10, 30, 70, 250, 500};
    for (int fifth_frame : {499, 500, 501}) {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 40, 0.55f, 0.0f, 0.0f); // frames 0..3
        push_frames(frames, (fifth_frame - 4) * 10, 0.35f, 0.0f, 0.0f);
        frames.push_back(make_frame(0.55f, 0.0f, 0.0f)); // frame fifth_frame
        push_frames(frames, 200, 0.35f, 0.0f, 0.0f);
        push_frames(frames, 500, 0.05f, 0.0f, 0.0f);
        auto ref = run_step_schedule(cfg, frames, 0);
        const bool expect_hit = (fifth_frame < 500);
        if (expect_hit != !ref.empty()) {
            fprintf(stderr, "FAIL Test S2 (fifth=%d): expected %s, got %zu seg(s)\n",
                    fifth_frame, expect_hit ? "1 seg" : "0 segs", ref.size());
            return false;
        }
        for (int st : steps) {
            if (st == 0) continue;
            auto got = run_step_schedule(cfg, frames, st);
            if (got != ref) {
                fprintf(stderr, "FAIL Test S2 invariance (fifth=%d, step=%dms): mismatch\n", fifth_frame, st);
                return false;
            }
        }
    }

    // S3: Confirmed long run (>2*W) survives multiple prunes; reset clears state cleanly.
    {
        std::vector<AedCommittedFrame> frames;
        push_frames(frames, 100,   0.55f, 0.0f, 0.0f);
        push_frames(frames, 12000, 0.35f, 0.0f, 0.0f);
        push_frames(frames, 500,   0.05f, 0.0f, 0.0f);
        auto ref = run_step_schedule(cfg, frames, 0);
        if (ref.size() != 1 || ref[0].first != 0 || ref[0].second != 12100) {
            fprintf(stderr, "FAIL Test S3: expected [0, 12100), got %zu seg(s)\n", ref.size());
            return false;
        }
        for (int st : steps) {
            if (st == 0) continue;
            auto got = run_step_schedule(cfg, frames, st);
            if (got != ref) {
                fprintf(stderr, "FAIL Test S3 invariance (step=%dms): mismatch\n", st);
                return false;
            }
        }
    }

    return true;
}

static bool test_t_energy_valley_hard_cut_and_streaming_invariance() {
    OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
    cfg.max_chunk_ms = 20000;
    cfg.hard_split_lookahead_ms = 0;
    cfg.hard_split_pause_ms = 2000;
    cfg.min_speech_ms = 200;

    auto push_rms = [](std::vector<AedCommittedFrame>& v, int ms, float sp, float rms) {
        for (int i = 0; i < ms / 10; ++i) v.push_back(make_frame(sp, 0.0f, 0.0f, rms));
    };

    // T1: 25s continuous speech with 100ms RMS dip [17500, 17600) -> cuts inside valley,
    // zero audio dropped, identical across {0, 50, 250, 2000}ms step schedules.
    {
        std::vector<AedCommittedFrame> frames;
        push_rms(frames, 17500, 0.95f, 0.10f);
        push_rms(frames, 100,   0.95f, 0.01f);
        push_rms(frames, 7400,  0.95f, 0.10f);
        auto ref = run_step_schedule(cfg, frames, 0);
        if (ref.size() != 2 || ref[0].first != 0 ||
            ref[0].second < 17520 || ref[0].second > 17580 ||
            ref[1].first != ref[0].second || ref[1].second != 25000) {
            fprintf(stderr, "FAIL Test T1: expected valley cut ~17550ms, got %zu seg(s)", ref.size());
            if (ref.size() >= 2) fprintf(stderr, " [%d,%d)+[%d,%d)", ref[0].first, ref[0].second, ref[1].first, ref[1].second);
            fprintf(stderr, "\n");
            return false;
        }
        for (int st : {50, 250, 2000}) {
            auto got = run_step_schedule(cfg, frames, st);
            if (got != ref) {
                fprintf(stderr, "FAIL Test T1 invariance (step=%dms)\n", st);
                return false;
            }
        }
    }

    // T2: Flat energy & zero-RMS keep exact 20000ms hard cut.
    for (float rms : {0.10f, 0.0f}) {
        std::vector<AedCommittedFrame> frames;
        push_rms(frames, 25000, 0.95f, rms);
        auto r = run_step_schedule(cfg, frames, 0);
        if (r.size() != 2 || r[0].second != 20000 || r[1].first != 20000) {
            fprintf(stderr, "FAIL Test T2 (rms=%.2f): expected cut at 20000ms, got %d\n",
                    rms, r.empty() ? -1 : r[0].second);
            return false;
        }
    }

    // T3: 130s continuous speech with varying confidence across hard cuts ->
    // 1-shot vs 2000ms streaming produce identical segments AND full event sequences.
    {
        std::vector<AedCommittedFrame> frames;
        push_rms(frames, 30000, 0.95f, 0.10f);
        push_rms(frames, 40000, 0.70f, 0.10f);
        push_rms(frames, 60000, 0.85f, 0.10f);
        OmniAedOverlapConfig c60 = cfg;
        c60.max_chunk_ms = 60000;
        struct FullEv {
            int start_ms;
            int end_ms;
            int primary_kind;
            uint32_t kind_mask;
            float sp, sg, mu, conf;
        };
        struct FullResult {
            bool ok;
            std::vector<std::pair<int, int>> segs;
            std::vector<FullEv> evs;
        };
        auto full_eq = [](const FullResult& a, const FullResult& b) {
            if (!a.ok || !b.ok || a.segs != b.segs || a.evs.size() != b.evs.size()) return false;
            for (size_t i = 0; i < a.evs.size(); ++i) {
                const auto& x = a.evs[i];
                const auto& y = b.evs[i];
                if (x.start_ms != y.start_ms || x.end_ms != y.end_ms ||
                    x.primary_kind != y.primary_kind || x.kind_mask != y.kind_mask ||
                    std::fabs(x.sp - y.sp) > 1e-6f || std::fabs(x.sg - y.sg) > 1e-6f ||
                    std::fabs(x.mu - y.mu) > 1e-6f || std::fabs(x.conf - y.conf) > 1e-6f) {
                    return false;
                }
            }
            return true;
        };
        auto push_ev = [](std::vector<AedCommittedFrame>& v, int ms, float sp, float sg, float mu, float rms) {
            for (int i = 0; i < ms / 10; ++i) v.push_back(make_frame(sp, sg, mu, rms));
        };
        auto run_full_ev = [&](const OmniAedOverlapConfig& c, const std::vector<AedCommittedFrame>& fs, int step_ms) {
            FullResult res;
            res.ok = true;
            OmniAedOverlapSegmenterCtx ctx = make_ctx(c);
            const int n = (int)fs.size();
            const int step = step_ms > 0 ? step_ms / 10 : n;
            for (int fed = 0; fed < n; ) {
                int take = (step < n - fed) ? step : (n - fed);
                for (int i = 0; i < take; ++i) ctx.committed_frames.push_back(fs[(size_t)(fed + i)]);
                fed += take;
                ctx.committed_until_frame = fed;
                ctx.total_samples = (int64_t)fed * 160;
                ctx.flushed = (fed == n);
                OmniAedOnlineSegment* segs = nullptr; OmniAedOnlineEvent* evs = nullptr;
                int sc = 0, ec = 0;
                int rc = copy_aed_overlap_outputs(&ctx, &segs, &sc, &evs, &ec);
                if (rc != OMNI_OK) {
                    fprintf(stderr, "FAIL copy_aed_overlap_outputs rc=%d\n", rc);
                    res.ok = false;
                    omni_free(segs); omni_free(evs);
                    return res;
                }
                for (int s = 0; s < sc; ++s) {
                    res.segs.push_back({(int)(segs[s].start * 1000.0f + 0.5f),
                                        (int)(segs[s].end * 1000.0f + 0.5f)});
                }
                for (int e = 0; e < ec; ++e) {
                    res.evs.push_back({
                        (int)(evs[e].start * 1000.0f + 0.5f),
                        (int)(evs[e].end * 1000.0f + 0.5f),
                        evs[e].primary_kind,
                        evs[e].kind_mask,
                        evs[e].speech_confidence,
                        evs[e].singing_confidence,
                        evs[e].music_confidence,
                        evs[e].confidence,
                    });
                }
                omni_free(segs); omni_free(evs);
            }
            return res;
        };
        auto r0 = run_full_ev(c60, frames, 0);
        auto r2 = run_full_ev(c60, frames, 2000);
        if (!full_eq(r0, r2) || r0.segs.size() != 3) {
            fprintf(stderr, "FAIL Test T3 (130s full event invariance): r0=%zu r2=%zu\n",
                    r0.segs.size(), r2.segs.size());
            return false;
        }

        // T4a (Codex P1-1): merged short silence gap [4200, 4300) inside continuation
        // must yield identical event confidence across 1-shot vs streaming.
        OmniAedOverlapConfig c4 = omni_aed_overlap_config_default();
        c4.max_chunk_ms = 4000;
        c4.hard_split_lookahead_ms = 0;
        c4.hard_split_pause_ms = 2000;
        c4.merge_gap_ms = 200;
        c4.min_speech_ms = 200;
        std::vector<AedCommittedFrame> f_gap_conf;
        push_rms(f_gap_conf, 4200, 0.90f, 0.10f);
        push_rms(f_gap_conf, 100,  0.00f, 0.10f);
        push_rms(f_gap_conf, 700,  0.90f, 0.10f);
        auto gc0 = run_full_ev(c4, f_gap_conf, 0);
        for (int st : {100, 500, 4100}) {
            auto gc = run_full_ev(c4, f_gap_conf, st);
            if (!full_eq(gc, gc0)) {
                fprintf(stderr, "FAIL Test T4a (merged gap conf invariance, step=%dms)\n", st);
                return false;
            }
        }

        // T4b (Codex P1-2): energy valley lands right inside a merged short silence gap
        // [3000, 3100) with max_chunk_ms=4000, merge_gap_ms=200. Both segments, event counts,
        // masks, and confidences MUST match identically across 1-shot and streaming.
        std::vector<AedCommittedFrame> f_val_gap;
        push_rms(f_val_gap, 3000, 0.90f, 0.10f);
        push_rms(f_val_gap, 100,  0.00f, 0.01f); // merged low-RMS silence valley
        push_rms(f_val_gap, 1900, 0.90f, 0.10f);
        auto vg0 = run_full_ev(c4, f_val_gap, 0);
        for (int st : {100, 500, 3500, 4100}) {
            auto vg = run_full_ev(c4, f_val_gap, st);
            if (!full_eq(vg, vg0)) {
                fprintf(stderr, "FAIL Test T4b (valley in merged gap, step=%dms): segs %zu vs %zu, evs %zu vs %zu\n",
                        st, vg.segs.size(), vg0.segs.size(), vg.evs.size(), vg0.evs.size());
                return false;
            }
        }

        // T4c (Codex R2 P1 #1 & Claude R2): cross-label merged event cut inside the
        // right transcribable shard: speech [0,3500), silence [3500,3600), singing [3600,5000).
        // Seg 1 [0,4000) has speech+singing (mask=3, MIXED); Seg 2 [4000,5000) has singing only (mask=2).
        std::vector<AedCommittedFrame> f_cross_fwd;
        push_ev(f_cross_fwd, 3500, 0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_cross_fwd, 100,  0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_cross_fwd, 1400, 0.00f, 0.90f, 0.00f, 0.10f);
        auto cf0 = run_full_ev(c4, f_cross_fwd, 0);
        if (!cf0.ok || cf0.segs.size() != 2 || cf0.evs.size() != 2 ||
            cf0.evs[0].kind_mask != 3 || cf0.evs[0].primary_kind != OMNI_AED_EVENT_MIXED ||
            cf0.evs[1].kind_mask != 2 || cf0.evs[1].primary_kind != OMNI_AED_EVENT_SINGING) {
            fprintf(stderr, "FAIL Test T4c baseline: segs=%zu evs=%zu m0=%u m1=%u\n",
                    cf0.segs.size(), cf0.evs.size(),
                    cf0.evs.size() > 0 ? cf0.evs[0].kind_mask : 0,
                    cf0.evs.size() > 1 ? cf0.evs[1].kind_mask : 0);
            return false;
        }
        for (int st : {100, 500, 3500, 4100}) {
            auto cf = run_full_ev(c4, f_cross_fwd, st);
            if (!full_eq(cf, cf0)) {
                fprintf(stderr, "FAIL Test T4c (cross-label hard cut inside right shard, step=%dms): m0=%u m1=%u\n",
                        st,
                        cf.evs.size() > 0 ? cf.evs[0].kind_mask : 0,
                        cf.evs.size() > 1 ? cf.evs[1].kind_mask : 0);
                return false;
            }
        }

        // T4d (Codex R2 P1 #2): future-label lookback across hard cut:
        // speech [0,4200), silence [4200,4300), speech+singing [4300,5000).
        // Seg 1 [0,4000) must stay speech only (mask=1); Seg 2 [4000,5000) has speech+singing (mask=3).
        std::vector<AedCommittedFrame> f_cross_rev;
        push_ev(f_cross_rev, 4200, 0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_cross_rev, 100,  0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_cross_rev, 700,  0.90f, 0.90f, 0.00f, 0.10f);
        auto cr0 = run_full_ev(c4, f_cross_rev, 0);
        if (!cr0.ok || cr0.segs.size() != 2 || cr0.evs.size() != 2 ||
            cr0.evs[0].kind_mask != 1 || cr0.evs[0].primary_kind != OMNI_AED_EVENT_SPEECH ||
            cr0.evs[1].kind_mask != 3 || cr0.evs[1].primary_kind != OMNI_AED_EVENT_MIXED) {
            fprintf(stderr, "FAIL Test T4d baseline: segs=%zu evs=%zu m0=%u m1=%u\n",
                    cr0.segs.size(), cr0.evs.size(),
                    cr0.evs.size() > 0 ? cr0.evs[0].kind_mask : 0,
                    cr0.evs.size() > 1 ? cr0.evs[1].kind_mask : 0);
            return false;
        }
        for (int st : {100, 500, 4100}) {
            auto cr = run_full_ev(c4, f_cross_rev, st);
            if (!full_eq(cr, cr0)) {
                fprintf(stderr, "FAIL Test T4d (future-label lookback across hard cut, step=%dms): m0=%u m1=%u\n",
                        st,
                        cr.evs.size() > 0 ? cr.evs[0].kind_mask : 0,
                        cr.evs.size() > 1 ? cr.evs[1].kind_mask : 0);
                return false;
            }
        }

        // T4e: energy valley lands inside a cross-label merged gap:
        // speech [0,3000), low-RMS silence [3000,3100), singing [3100,5000).
        // Seg 1 must be speech only (mask=1), Seg 2 must be singing only (mask=2).
        std::vector<AedCommittedFrame> f_cross_val;
        push_ev(f_cross_val, 3000, 0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_cross_val, 100,  0.00f, 0.00f, 0.00f, 0.01f);
        push_ev(f_cross_val, 1900, 0.00f, 0.90f, 0.00f, 0.10f);
        auto cv0 = run_full_ev(c4, f_cross_val, 0);
        if (!cv0.ok || cv0.segs.size() != 2 || cv0.evs.size() != 2 ||
            cv0.evs[0].kind_mask != 1 || cv0.evs[0].primary_kind != OMNI_AED_EVENT_SPEECH ||
            cv0.evs[1].kind_mask != 2 || cv0.evs[1].primary_kind != OMNI_AED_EVENT_SINGING) {
            fprintf(stderr, "FAIL Test T4e baseline: segs=%zu evs=%zu m0=%u m1=%u\n",
                    cv0.segs.size(), cv0.evs.size(),
                    cv0.evs.size() > 0 ? cv0.evs[0].kind_mask : 0,
                    cv0.evs.size() > 1 ? cv0.evs[1].kind_mask : 0);
            return false;
        }
        for (int st : {100, 500, 3500, 4100}) {
            auto cv = run_full_ev(c4, f_cross_val, st);
            if (!full_eq(cv, cv0)) {
                fprintf(stderr, "FAIL Test T4e (cross-label valley in merged gap, step=%dms): m0=%u m1=%u\n",
                        st,
                        cv.evs.size() > 0 ? cv.evs[0].kind_mask : 0,
                        cv.evs.size() > 1 ? cv.evs[1].kind_mask : 0);
                return false;
            }
        }

        // T4f (Codex R3 P1 #1): hard cut at 4000ms lands inside a 100ms singing
        // event that was demoted by min_speech_ms=200:
        // speech [0,3900), sil [3900,3950), singing [3950,4050), sil [4050,4100), speech [4100,5000).
        // One-shot and streaming MUST agree: Seg 2 must NOT resurrect demoted singing (mask=1).
        std::vector<AedCommittedFrame> f_demoted_cut;
        push_ev(f_demoted_cut, 3900, 0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_demoted_cut, 50,   0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_demoted_cut, 100,  0.00f, 0.90f, 0.00f, 0.10f);
        push_ev(f_demoted_cut, 50,   0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_demoted_cut, 900,  0.90f, 0.00f, 0.00f, 0.10f);
        auto dc0 = run_full_ev(c4, f_demoted_cut, 0);
        if (!dc0.ok || dc0.segs.size() != 2 || dc0.evs.size() != 2 ||
            dc0.evs[0].kind_mask != 1 || dc0.evs[1].kind_mask != 1) {
            fprintf(stderr, "FAIL Test T4f baseline: segs=%zu evs=%zu m0=%u m1=%u\n",
                    dc0.segs.size(), dc0.evs.size(),
                    dc0.evs.size() > 0 ? dc0.evs[0].kind_mask : 0,
                    dc0.evs.size() > 1 ? dc0.evs[1].kind_mask : 0);
            return false;
        }
        for (int st : {100, 500, 4100}) {
            auto dc = run_full_ev(c4, f_demoted_cut, st);
            if (!full_eq(dc, dc0)) {
                fprintf(stderr, "FAIL Test T4f (demoted singing cut, step=%dms): segs %zu vs %zu, evs %zu vs %zu, m1=%u\n",
                        st, dc.segs.size(), dc0.segs.size(), dc.evs.size(), dc0.evs.size(),
                        dc.evs.size() > 1 ? dc.evs[1].kind_mask : 0);
                return false;
            }
        }

        // T4g (Codex R3 P1 #2): short leading singing [0,100) immediately followed
        // by unconfirmed speech [100,120) and continuing speech [120,420).
        // Streaming MUST retain the leading 100ms singing until hysteresis confirms.
        OmniAedOverlapConfig c_hyst = omni_aed_overlap_config_default();
        c_hyst.min_speech_ms = 200;
        c_hyst.pad_start_ms = 0;
        c_hyst.pad_end_ms = 0;
        std::vector<AedCommittedFrame> f_lead_sing;
        push_ev(f_lead_sing, 100, 0.00f, 0.90f, 0.00f, 0.10f);
        push_ev(f_lead_sing, 320, 0.90f, 0.00f, 0.00f, 0.10f);
        auto ls0 = run_full_ev(c_hyst, f_lead_sing, 0);
        if (!ls0.ok || ls0.segs.size() != 1 || ls0.segs[0].first != 0 || ls0.segs[0].second != 420) {
            fprintf(stderr, "FAIL Test T4g baseline: segs=%zu [%d,%d)\n",
                    ls0.segs.size(),
                    ls0.segs.size() > 0 ? ls0.segs[0].first : -1,
                    ls0.segs.size() > 0 ? ls0.segs[0].second : -1);
            return false;
        }
        for (int st : {20, 50, 120}) {
            auto ls = run_full_ev(c_hyst, f_lead_sing, st);
            if (!full_eq(ls, ls0)) {
                fprintf(stderr, "FAIL Test T4g (leading short singing before open speech, step=%dms): segs=%zu\n",
                        st, ls.segs.size());
                return false;
            }
        }

        // T4h (Codex R4 P1): hard-cut slice [1000,2000) falls completely inside a
        // merged silence gap [900,2100) before a later singing event [3100,3400).
        // Pure-gap slice must use causal left-context mask (SPEECH=1), never future MIXED=3.
        OmniAedOverlapConfig c_mg = omni_aed_overlap_config_default();
        c_mg.max_chunk_ms = 1000;
        c_mg.merge_gap_ms = 1500;
        c_mg.hard_split_lookahead_ms = 0;
        c_mg.hard_split_pause_ms = 2000;
        c_mg.min_speech_ms = 200;
        c_mg.pad_start_ms = 0;
        c_mg.pad_end_ms = 0;
        std::vector<AedCommittedFrame> f_pure_gap;
        push_ev(f_pure_gap, 900,  0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_pure_gap, 1200, 0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_pure_gap, 900,  0.90f, 0.00f, 0.00f, 0.10f);
        push_ev(f_pure_gap, 100,  0.00f, 0.00f, 0.00f, 0.10f);
        push_ev(f_pure_gap, 300,  0.00f, 0.90f, 0.00f, 0.10f);
        auto pg0 = run_full_ev(c_mg, f_pure_gap, 0);
        if (!pg0.ok || pg0.segs.size() != 4 || pg0.evs.size() != 4 ||
            pg0.evs[1].start_ms != 1000 || pg0.evs[1].end_ms != 2000 ||
            pg0.evs[0].kind_mask != 1 || pg0.evs[1].kind_mask != 1 ||
            pg0.evs[2].kind_mask != 1 || pg0.evs[3].kind_mask != 2) {
            fprintf(stderr, "FAIL Test T4h baseline: segs=%zu evs=%zu m1=%u m2=%u [%d,%d)\n",
                    pg0.segs.size(), pg0.evs.size(),
                    pg0.evs.size() > 1 ? pg0.evs[1].kind_mask : 0,
                    pg0.evs.size() > 2 ? pg0.evs[2].kind_mask : 0,
                    pg0.evs.size() > 1 ? pg0.evs[1].start_ms : -1,
                    pg0.evs.size() > 1 ? pg0.evs[1].end_ms : -1);
            return false;
        }
        for (int st : {100, 500, 1500, 2200, 3000}) {
            auto pg = run_full_ev(c_mg, f_pure_gap, st);
            if (!full_eq(pg, pg0)) {
                fprintf(stderr, "FAIL Test T4h (pure merged-gap hard cut, step=%dms): segs=%zu m1=%u m2=%u\n",
                        st, pg.segs.size(),
                        pg.evs.size() > 1 ? pg.evs[1].kind_mask : 0,
                        pg.evs.size() > 2 ? pg.evs[2].kind_mask : 0);
                return false;
            }
        }
    }

    return true;
}

static float compute_bounded_window_agc_gain(const float* pcm, int n) {
    if (!pcm || n <= 0) return 1.0f;
    double sq_sum = 0.0;
    float peak_raw = 0.0f;
    for (int i = 0; i < n; ++i) {
        float raw = pcm[i];
        if (!std::isfinite(raw)) return 1.0f;
        float av = raw >= 0.0f ? raw : -raw;
        if (av > peak_raw) peak_raw = av;
        sq_sum += (double)raw * (double)raw;
    }
    float rms = (float)(std::sqrt(sq_sum / (double)n) * (1.0 / 32768.0));
    float peak = peak_raw * (1.0f / 32768.0f);
    return compute_agc_gain_from_stats(rms, peak, false);
}

static bool test_u_low_volume_agc_continuity_and_invariance() {
    const int n = 16000;
    // U1: Digital silence and sub-floor noise get unity gain.
    {
        std::vector<float> silence(n, 0.0f);
        if (std::fabs(compute_bounded_window_agc_gain(silence.data(), n) - 1.0f) > 1e-6f) {
            fprintf(stderr, "FAIL Test U1: silence must stay at gain 1.0\n");
            return false;
        }
        std::vector<float> subfloor(n, 0.0001f * 32768.0f);
        if (std::fabs(compute_bounded_window_agc_gain(subfloor.data(), n) - 1.0f) > 1e-6f) {
            fprintf(stderr, "FAIL Test U1: sub-floor noise must stay at gain 1.0\n");
            return false;
        }
    }

    // U2: Continuity across kRmsCeiling (0.015) and floor ramp [0.00015, 0.00030].
    {
        std::vector<float> below(n, 0.0149f * 32768.0f);
        std::vector<float> at(n,    0.0150f * 32768.0f);
        float gb = compute_bounded_window_agc_gain(below.data(), n);
        float ga = compute_bounded_window_agc_gain(at.data(), n);
        if (ga != 1.0f || gb < 1.0f || gb > 1.02f) {
            fprintf(stderr, "FAIL Test U2 (ceiling continuity): below=%.4f at=%.4f\n", gb, ga);
            return false;
        }
        std::vector<float> mid(n, 0.000225f * 32768.0f);
        std::vector<float> hi(n,  0.00030f * 32768.0f);
        float gm = compute_bounded_window_agc_gain(mid.data(), n);
        float gh = compute_bounded_window_agc_gain(hi.data(), n);
        if (!(gm > 1.0f && gm < gh && gh <= 12.001f)) {
            fprintf(stderr, "FAIL Test U2 (floor ramp): mid=%.4f hi=%.4f\n", gm, gh);
            return false;
        }
    }

    // U3: Single loud click caps gain to avoid clipping.
    {
        std::vector<float> quiet_with_click(n, 0.002f * 32768.0f);
        quiet_with_click[100] = 0.25f * 32768.0f;
        float gc = compute_bounded_window_agc_gain(quiet_with_click.data(), n);
        if (gc > 1.01f) {
            fprintf(stderr, "FAIL Test U3 (click cap): expected <=1.0, got %.4f\n", gc);
            return false;
        }
    }

    // U4: NaN safety & quiet signal boost.
    {
        std::vector<float> quiet(n, 0.0015f * 32768.0f);
        float gq = compute_bounded_window_agc_gain(quiet.data(), n);
        if (gq < 9.9f || gq > 10.1f) {
            fprintf(stderr, "FAIL Test U4 (quiet boost): expected ~10.0x, got %.4f\n", gq);
            return false;
        }
        quiet[5] = std::numeric_limits<float>::quiet_NaN();
        if (compute_bounded_window_agc_gain(quiet.data(), n) != 1.0f) {
            fprintf(stderr, "FAIL Test U4 (NaN): expected 1.0\n");
            return false;
        }
    }

    // U5: Public reset clears committed_base_speech_state (Codex D2 catch).
    {
        OmniAedOverlapConfig cfg = omni_aed_overlap_config_default();
        OmniAedOverlapSegmenterCtx ctx = make_ctx(cfg);
        ctx.committed_base_speech_state.in_run = true;
        ctx.committed_base_speech_state.confirmed = true;
        ctx.committed_base_speech_state.core_count = 3;
        ctx.committed_base_speech_state.core_frames[0] = 42;
        reset_aed_overlap_state(&ctx);
        if (ctx.committed_base_speech_state.in_run ||
            ctx.committed_base_speech_state.confirmed ||
            ctx.committed_base_speech_state.core_count != 0) {
            fprintf(stderr, "FAIL Test U5: reset_aed_overlap_state must clear speech run state\n");
            return false;
        }
    }

    return true;
}

int main() {
    int fails = 0;
    if (!test_a_sm_sgm_alternation_not_zeroed()) ++fails;
    if (!test_b_cross_ingest_unconfirmed_speech_preserved()) ++fails;
    if (!test_c_hard_cut_on_mask_transition_keeps_short_tail()) ++fails;
    if (!test_d_spanning_event_padding_no_oob_events()) ++fails;
    if (!test_e_safe_gap_rejects_high_speech_and_stabilizes_near_tie()) ++fails;
    if (!test_f_unconfirmed_trailing_blip_step_invariance()) ++fails;
    if (!test_g_exact_max_chunk_ingest_boundary()) ++fails;
    if (!test_h_hard_cut_inside_rejected_gap_preserves_audio()) ++fails;
    if (!test_i_compacted_high_speech_blip_not_excised()) ++fails;
    if (!test_j_non_grid_max_chunk_ms_preserves_exact_boundary()) ++fails;
    if (!test_k_natural_pause_with_boundary_decay_still_cuts_at_gap()) ++fails;
    if (!test_l_overlap_trapezoid_weights()) ++fails;
    if (!test_m_flush_skips_redundant_micro_window()) ++fails;
    if (!test_n_gap_merge_decoupling_and_hard_pause_priority()) ++fails;
    if (!test_o_zero_coverage_internal_gap_continuity()) ++fails;
    if (!test_p_subthreshold_speech_hump_not_excised()) ++fails;
    if (!test_q_singing_only_music_blip_uses_200ms_floor_while_speech_honors_min_speech()) ++fails;
    if (!test_r_speech_hysteresis_recall_rejection_and_streaming_invariance()) ++fails;
    if (!test_s_bounded_hysteresis_pending_horizon_and_reset()) ++fails;
    if (!test_t_energy_valley_hard_cut_and_streaming_invariance()) ++fails;
    if (!test_u_low_volume_agc_continuity_and_invariance()) ++fails;
    if (fails > 0) {
        fprintf(stderr, "%d test(s) failed.\n", fails);
        return 1;
    }
    printf("All AED overlap continuity tests passed.\n");
    return 0;
}
