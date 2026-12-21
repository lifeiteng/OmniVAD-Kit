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
#include <vector>

static bool check_rc(int rc, const char* label) {
    if (rc != OMNI_OK) {
        fprintf(stderr, "FAIL %s: rc=%d (expected OMNI_OK)\n", label, rc);
        return false;
    }
    return true;
}

static AedCommittedFrame make_frame(float speech, float singing, float music) {
    AedCommittedFrame f;
    f.speech = speech;
    f.singing = singing;
    f.music = music;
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
    ctx.continuation_start_ms = -1;
    ctx.emitted_until_ms = 0;
    ctx.emitted_padded_until_ms = 0;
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
    if (r_one.size() < 2 || r_one[0].second != 12000 || r_one[1].first != 12500) {
        fprintf(stderr, "FAIL Test K (natural pause decay): expected gap cut [12000, 12500), got seg0_end=%d seg1_start=%d\n",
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
    if (r_music.size() < 2 || r_music[0].second != 12000 || r_music[1].first != 12500) {
        fprintf(stderr, "FAIL Test K2 (MUSIC shard pause decay): expected gap cut [12000, 12500), got seg0_end=%d seg1_start=%d\n",
                r_music.size() > 0 ? r_music[0].second : -1,
                r_music.size() > 1 ? r_music[1].first : -1);
        return false;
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
    if (fails > 0) {
        fprintf(stderr, "%d test(s) failed.\n", fails);
        return 1;
    }
    printf("All AED overlap continuity tests passed.\n");
    return 0;
}
