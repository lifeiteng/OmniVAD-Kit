/*
 * OmniVAD Unified C API
 *
 * Three model types through a single header:
 *   1. VAD        — whole-audio speech segmentation with post-processing
 *   2. Stream VAD — frame-by-frame speech detection with packed cache
 *   3. AED        — whole-audio audio event detection (speech/singing/music)
 *
 * All models use 80-dim log-mel fbank features (25ms window, 10ms shift,
 * Povey window, pre-emphasis 0.97) and ncnn for inference.
 *
 * Audio input: two formats only. Same convention across all 3 model types.
 *   <fn>()       — float* in [-1.0, 1.0] (Web Audio, soundfile, torch)
 *   <fn>_int16() — int16_t* PCM (WAV files, microphones)
 *
 * Wrappers (Python, TS) MUST dispatch by dtype only — never do scaling
 * or format conversion themselves. All scaling lives in the C entries:
 * the f32 entry multiplies by 32768.0f, the int16 entry casts to float.
 *
 * Usage:
 *   OmniVadHandle vad = omni_vad_create("vad.omnivad", NULL);
 *   omni_vad_detect_int16(vad, pcm, n, &config, &segments, &count);
 *   omni_vad_destroy(vad);
 */

#ifndef OMNIVAD_H
#define OMNIVAD_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

/* Export macro: dllexport/dllimport on Windows; default visibility elsewhere
 * so omni_* symbols survive -fvisibility=hidden builds (e.g. when the API
 * sources are compiled directly into a host shared library). */
#if defined(_WIN32) && defined(OMNIVAD_SHARED)
  #define OMNIVAD_API __declspec(dllexport)
#elif defined(_WIN32) && defined(OMNIVAD_IMPORT)
  #define OMNIVAD_API __declspec(dllimport)
#elif defined(_WIN32)
  #define OMNIVAD_API
#else
  #define OMNIVAD_API __attribute__((visibility("default")))
#endif

/* -------------------------------------------------------------------------- */
/*  Version                                                                   */
/* -------------------------------------------------------------------------- */

#define OMNIVAD_VERSION_MAJOR 1
#define OMNIVAD_VERSION_MINOR 0
#define OMNIVAD_VERSION_PATCH 0

/* -------------------------------------------------------------------------- */
/*  Shared types                                                              */
/* -------------------------------------------------------------------------- */

/** Status and error codes returned by public API functions. */
typedef enum {
    OMNI_OK                  =  0,
    OMNI_ERR_NULL_HANDLE     = -1,
    OMNI_ERR_NULL_POINTER    = -2,
    OMNI_ERR_LOAD_BUNDLE     = -3,
    OMNI_ERR_LOAD_PARAM      = -4,
    OMNI_ERR_LOAD_MODEL      = -5,
    OMNI_ERR_LOAD_CMVN       = -6,
    OMNI_ERR_NO_FRAMES       = -7,
    OMNI_ERR_INFERENCE       = -8,
    OMNI_ERR_OUT_OF_MEMORY   = -9,
    OMNI_ERR_INVALID_ARG     = -10,
} OmniErrorCode;

/** A time segment with start/end in seconds. */
typedef struct {
    float start;    /* segment start time in seconds */
    float end;      /* segment end time in seconds */
} OmniSegment;

/** AED event class identifiers. */
typedef enum {
    OMNI_AED_SPEECH  = 0,
    OMNI_AED_SINGING = 1,
    OMNI_AED_MUSIC   = 2,
} OmniAedClass;

/** A labeled time segment for AED. */
typedef struct {
    float start;            /* segment start time in seconds */
    float end;              /* segment end time in seconds */
    OmniAedClass cls;       /* event class */
    float confidence;       /* average confidence over the segment */
} OmniAedSegment;

/* -------------------------------------------------------------------------- */
/*  Post-processing configuration                                             */
/* -------------------------------------------------------------------------- */

/**
 * Post-processing parameters applied to raw frame-level probabilities
 * to produce clean segments.
 *
 * Algorithm (matches Python VadPostprocessor exactly):
 *   1. Causal moving-average smoothing of probabilities.
 *   2. Binary threshold: frame is active if smoothed_prob >= threshold.
 *   3. 4-state machine: requires min_speech continuous speech to confirm,
 *      and min_silence continuous silence to end.
 *   4. Fix smooth window start: extend speech start backward.
 *   5. Merge short silence gaps < merge_silence_frames.
 *   6. Extend speech segments by extend_speech_frames in both directions.
 *   7. Force-split segments longer than max_speech_frames at lowest-prob point.
 *   8. Convert frame indices to timestamps: frame_idx * 0.01 seconds.
 */
typedef struct {
    float threshold;            /* activation threshold (default: 0.4)             */
    int   smooth_window_size;   /* causal moving-average window (default: 5)       */
    int   min_speech_frames;    /* min frames to confirm speech (default: 20)       */
    int   min_silence_frames;   /* min frames to confirm silence end (default: 20)  */
    int   max_speech_frames;    /* force-split longer segments (default: 3000 = 30s)*/
    int   merge_silence_frames; /* merge silence gaps shorter than this (default: 0)*/
    int   extend_speech_frames; /* extend speech N frames each side (default: 0)    */
} OmniPostConfig;

/** Return a default post-processing config. */
OMNIVAD_API OmniPostConfig omni_post_config_default(void);

/* -------------------------------------------------------------------------- */
/*  1. VAD (whole audio -> speech segments)                                   */
/* -------------------------------------------------------------------------- */

/** Opaque handle for VAD. */
typedef struct OmniVadCtx* OmniVadHandle;

/**
 * Create a VAD instance from a .omnivad bundle file.
 *
 * @param bundle_path path to .omnivad bundle file
 * @param out_error   receives OMNI_OK on success or a detailed error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniVadHandle omni_vad_create(const char* bundle_path, int* out_error);

/**
 * Create a VAD instance from an in-memory .omnivad bundle.
 *
 * @param data       pointer to bundle bytes
 * @param size       bundle size in bytes
 * @param out_error  receives OMNI_OK on success or error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniVadHandle omni_vad_create_from_buffer(const void* data, int size, int* out_error);

/** Detect speech segments from float audio [-1.0, 1.0].
 * A non-empty clip under 400 samples succeeds with a NULL output and zero count. */
OMNIVAD_API int omni_vad_detect(
    OmniVadHandle handle,
    const float* audio_data,
    int num_samples,
    const OmniPostConfig* config,
    OmniSegment** out_segments,
    int* out_count
);

/** Int16 PCM variant of omni_vad_detect, with the same short-clip behavior. */
OMNIVAD_API int omni_vad_detect_int16(
    OmniVadHandle handle,
    const int16_t* audio_data,
    int num_samples,
    const OmniPostConfig* config,
    OmniSegment** out_segments,
    int* out_count
);

/** Get per-frame speech probabilities from float audio [-1.0, 1.0].
 * A non-empty clip under 400 samples succeeds with a NULL output and zero frames. */
OMNIVAD_API int omni_vad_detect_probs(
    OmniVadHandle handle,
    const float* audio_data, int num_samples,
    float** out_probs, int* out_frames
);

/** Int16 PCM variant of omni_vad_detect_probs, with the same short-clip behavior. */
OMNIVAD_API int omni_vad_detect_probs_int16(
    OmniVadHandle handle,
    const int16_t* audio_data, int num_samples,
    float** out_probs, int* out_frames
);

/** Destroy VAD and free all resources. */
OMNIVAD_API void omni_vad_destroy(OmniVadHandle handle);

/* -------------------------------------------------------------------------- */
/*  2. Stream VAD (frame-by-frame with packed cache [1,1024,19])              */
/* -------------------------------------------------------------------------- */

/** Opaque handle for stream VAD. */
typedef struct OmniStreamVadCtx* OmniStreamVadHandle;

/**
 * Configuration for streaming VAD post-processing.
 *
 * Bit-identical to upstream FireRedStreamVadConfig
 * (https://github.com/FireRedTeam/FireRedVAD/blob/main/fireredvad/stream_vad.py).
 *
 * The post-processing state machine has 4 states (SILENCE, POSSIBLE_SPEECH,
 * SPEECH, POSSIBLE_SILENCE) and emits is_speech_start / is_speech_end events
 * on confirmed transitions. See OmniStreamVadResult below.
 *
 * Defaults match upstream:
 *   threshold          = 0.5
 *   smooth_window_size = 5     (10ms hop -> 50ms causal smoothing)
 *   pad_start_frame    = 5     (extend confirmed start backward N frames;
 *                               clamped to >= smooth_window_size internally)
 *   min_speech_frame   = 8     (~80ms continuous speech to confirm START)
 *   max_speech_frame   = 2000  (~20s; force-split on hit)
 *   min_silence_frame  = 20    (~200ms continuous silence to confirm END)
 */
typedef struct {
    float threshold;          /* speech activation threshold [0, 1] */
    int   smooth_window_size; /* causal moving-average window in frames */
    int   pad_start_frame;    /* extend confirmed start backward N frames */
    int   min_speech_frame;   /* min continuous speech frames to confirm START */
    int   max_speech_frame;   /* force-split when SPEECH cnt hits this */
    int   min_silence_frame;  /* min continuous silence frames to confirm END */
} OmniStreamVadConfig;

/** Return the upstream-aligned default streaming VAD config. */
OMNIVAD_API OmniStreamVadConfig omni_stream_vad_config_default(void);

/**
 * Per-frame result from stream VAD, including segment-boundary events.
 *
 * Bit-identical to upstream StreamVadFrameResult.
 *
 * On every successful process() call:
 *   - confidence / smoothed_prob / is_speech / frame_idx are always populated.
 *   - is_speech_start = true on the frame that confirms a new SPEECH segment;
 *     speech_start_frame holds the (1-based) start frame index of that segment.
 *   - is_speech_end   = true on the frame that confirms a SPEECH end;
 *     speech_end_frame holds the (1-based) end frame index.
 *   - When max_speech_frame is hit mid-segment, the force-cut is split
 *     across TWO consecutive process() calls:
 *       Call N   : is_speech_end=true with speech_end_frame=N and
 *                  speech_start_frame=last_speech_start_frame (the
 *                  ORIGINAL start of the cut segment, not N).
 *                  is_speech_start is NOT set on this call.
 *                  Internally, ctx->hit_max_speech is latched here.
 *       Call N+1 : is_speech_start=true with speech_start_frame=N+1,
 *                  emitted via the hit_max_speech carry-over at the top
 *                  of state_transition(). The next force-cut, if any,
 *                  will land another max_speech_frame frames later.
 *     Wrappers that retire/free retained PCM on is_speech_end MUST keep
 *     frame N+1 reachable, otherwise the carry-over segment can never
 *     be built and the post-cut audio is silently lost.
 *
 * frame_idx is 1-based (matches upstream); convert to seconds via
 * frame_idx / 100.0  (10ms hop).
 */
typedef struct {
    float confidence;          /* raw model probability [0, 1] */
    float smoothed_prob;       /* causal moving-average of confidence */
    bool  is_speech;           /* smoothed_prob >= threshold */
    bool  is_speech_start;     /* this frame confirms a SPEECH segment start */
    bool  is_speech_end;       /* this frame confirms a SPEECH segment end */
    int   frame_idx;           /* 1-based frame index of the emitted frame */
    int   speech_start_frame;  /* 1-based; valid when is_speech_start, else -1 */
    int   speech_end_frame;    /* 1-based; valid when is_speech_end, else -1 */
} OmniStreamVadResult;

/**
 * Create a stream VAD instance from a .omnivad bundle file.
 *
 * @param bundle_path  path to .omnivad bundle file
 * @param config       post-processing config (NULL = use omni_stream_vad_config_default())
 * @param out_error    receives OMNI_OK on success or a detailed error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniStreamVadHandle omni_stream_vad_create(
    const char* bundle_path,
    const OmniStreamVadConfig* config,
    int* out_error
);

/**
 * Create a stream VAD instance from an in-memory .omnivad bundle.
 *
 * @param data       pointer to bundle bytes
 * @param size       bundle size in bytes
 * @param config     post-processing config (NULL = default)
 * @param out_error  receives OMNI_OK on success or error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniStreamVadHandle omni_stream_vad_create_from_buffer(
    const void* data,
    int size,
    const OmniStreamVadConfig* config,
    int* out_error
);

/**
 * Create a lightweight clone sharing model weights with fresh per-instance state.
 *
 * The clone shares the ncnn::Net and CMVN data with the source handle (via
 * reference counting), but has its own audio buffer, cache, frame offset, and
 * fbank. Ideal for multi-stream scenarios where many concurrent sessions share
 * the same model.
 *
 * @param handle     source stream VAD handle
 * @param out_error  receives OMNI_OK on success or error code on failure
 * @return new handle, or NULL on failure
 */
OMNIVAD_API OmniStreamVadHandle omni_stream_vad_clone(
    OmniStreamVadHandle handle,
    int* out_error
);

/**
 * Like omni_stream_vad_clone, but the new instance uses `config` instead of
 * `handle`'s config. The ncnn::Net and CMVN data are shared with `handle`
 * (ref-counted, no model load); audio buffer, cache, frame offset, fbank and
 * post-processing state are fresh; `handle`'s own config is not touched.
 *
 * `config` is validated exactly as in omni_stream_vad_create
 * (OMNI_ERR_INVALID_ARG on a bad value); NULL means
 * omni_stream_vad_config_default(), also as in create. The source may be
 * destroyed before or after its clones. Each handle must be used by one
 * thread at a time; different handles may run concurrently.
 *
 * @param handle     source stream VAD handle
 * @param config     post-processing config for the clone (NULL = default)
 * @param out_error  receives OMNI_OK on success or error code on failure
 * @return new handle, or NULL on failure
 */
OMNIVAD_API OmniStreamVadHandle omni_stream_vad_clone_with_config(
    OmniStreamVadHandle handle,
    const OmniStreamVadConfig* config,
    int* out_error
);

/**
 * Process one chunk of FP32 audio in [-1.0, 1.0] (typically 160 samples = 10ms).
 *
 * @param handle      stream VAD handle
 * @param audio_data  float samples in [-1.0, 1.0] (Web Audio, soundfile, torch)
 * @param num_samples number of samples (recommended: 160 for 10ms)
 * @param result      output per-frame result
 * @return OMNI_OK on success, OMNI_ERR_NO_FRAMES if buffering
 */
OMNIVAD_API int omni_stream_vad_process(
    OmniStreamVadHandle handle,
    const float* audio_data,
    int num_samples,
    OmniStreamVadResult* result
);

/**
 * Process one chunk of 16-bit PCM audio (typically 160 samples = 10ms @ 16kHz).
 *
 * @param handle      stream VAD handle
 * @param audio_data  16-bit PCM samples
 * @param num_samples number of samples (recommended: 160 for 10ms)
 * @param result      output per-frame result
 * @return OMNI_OK on success, OMNI_ERR_NO_FRAMES if buffering
 */
OMNIVAD_API int omni_stream_vad_process_int16(
    OmniStreamVadHandle handle,
    const int16_t* audio_data,
    int num_samples,
    OmniStreamVadResult* result
);

/** Batch mode: process entire audio as float [-1.0, 1.0], return per-frame probs. */
OMNIVAD_API int omni_stream_vad_detect_full(
    OmniStreamVadHandle handle,
    const float* audio_data,
    int num_samples,
    float** out_probs,
    int* out_frames
);

/** Batch mode: process entire audio as int16 PCM, return per-frame probs. */
OMNIVAD_API int omni_stream_vad_detect_full_int16(
    OmniStreamVadHandle handle,
    const int16_t* audio_data,
    int num_samples,
    float** out_probs,
    int* out_frames
);

/** Reset all internal state (cache, audio buffer, frame offset). */
OMNIVAD_API void omni_stream_vad_reset(OmniStreamVadHandle handle);

/** Get the 1-based count of processed frames so far (multiply by 0.01s for elapsed audio).
 *  Equivalent to OmniStreamVadResult.frame_idx of the most recent successful process() call. */
OMNIVAD_API int omni_stream_vad_get_frame_offset(OmniStreamVadHandle handle);

/** Destroy stream VAD and free all resources. */
OMNIVAD_API void omni_stream_vad_destroy(OmniStreamVadHandle handle);

/* -------------------------------------------------------------------------- */
/*  3. AED (whole audio -> speech/singing/music segments)                     */
/* -------------------------------------------------------------------------- */

/** Opaque handle for AED. */
typedef struct OmniAedCtx* OmniAedHandle;

/** Per-class post-processing configuration for AED. */
typedef struct {
    OmniPostConfig speech;
    OmniPostConfig singing;
    OmniPostConfig music;
} OmniAedPostConfig;

/** Return default AED post-processing config. */
OMNIVAD_API OmniAedPostConfig omni_aed_post_config_default(void);

/**
 * Create an AED instance from a .omnivad bundle file.
 *
 * @param bundle_path path to .omnivad bundle file
 * @param out_error   receives OMNI_OK on success or a detailed error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniAedHandle omni_aed_create(const char* bundle_path, int* out_error);

/**
 * Create an AED instance from an in-memory .omnivad bundle.
 *
 * @param data       pointer to bundle bytes
 * @param size       bundle size in bytes
 * @param out_error  receives OMNI_OK on success or error code on failure
 * @return handle, or NULL on failure
 */
OMNIVAD_API OmniAedHandle omni_aed_create_from_buffer(const void* data, int size, int* out_error);

/** Detect audio events from float audio [-1.0, 1.0]. */
OMNIVAD_API int omni_aed_detect(
    OmniAedHandle handle,
    const float* audio_data,
    int num_samples,
    const OmniAedPostConfig* config,
    OmniAedSegment** out_segments,
    int* out_count
);

/** Detect audio events from int16 PCM audio. */
OMNIVAD_API int omni_aed_detect_int16(
    OmniAedHandle handle,
    const int16_t* audio_data,
    int num_samples,
    const OmniAedPostConfig* config,
    OmniAedSegment** out_segments,
    int* out_count
);

/**
 * Get per-frame probabilities (3 classes) from float audio [-1.0, 1.0].
 * Output: out_probs[frame * 3 + class], class 0=speech, 1=singing, 2=music.
 */
OMNIVAD_API int omni_aed_detect_probs(
    OmniAedHandle handle,
    const float* audio_data, int num_samples,
    float** out_probs, int* out_frames
);

/** Get per-frame probabilities (3 classes) from int16 PCM audio. */
OMNIVAD_API int omni_aed_detect_probs_int16(
    OmniAedHandle handle,
    const int16_t* audio_data, int num_samples,
    float** out_probs, int* out_frames
);

/** Destroy AED handle and free all resources. */
OMNIVAD_API void omni_aed_destroy(OmniAedHandle handle);

/* -------------------------------------------------------------------------- */
/*  4. AED overlap segmenter (pseudo-streaming whole-window AED)              */
/* -------------------------------------------------------------------------- */

/** Opaque handle for AED overlap segmenter. */
typedef struct OmniAedOverlapSegmenterCtx* OmniAedOverlapSegmenterHandle;

/** AED overlap segmenter runtime and post-processing configuration. */
typedef struct {
    int hop_ms;
    int overlap_ms;
    int edge_guard_ms;           /* delay frame commit by this margin from the end of the latest hop (does not drop frames) */
    int hard_split_pause_ms;     /* force a segment boundary when a non-transcribable pause >= this */
    int max_chunk_ms;            /* nominal chunk cut target (commits delayed by hard_split_lookahead_ms) */
    int min_speech_ms;           /* drop non-continuation transcribable spans shorter than this */
    int merge_gap_ms;            /* bridge transcribable events across silence gaps <= this (< hard_split_pause_ms) */
    int music_gap_tolerance_ms;  /* bridge transcribable events across music-only gaps <= this (< hard_split_pause_ms) */
    int pad_start_ms;
    int pad_end_ms;
    float speech_threshold;
    float singing_threshold;
    float music_threshold;
    int hard_split_lookahead_ms; /* delay max-chunk commit; cut remains at max_chunk_ms */
} OmniAedOverlapConfig;

/** AED overlap event presentation kind. */
typedef enum {
    OMNI_AED_EVENT_SILENCE = 0,
    OMNI_AED_EVENT_SPEECH  = 1,
    OMNI_AED_EVENT_SINGING = 2,
    OMNI_AED_EVENT_MUSIC   = 3,
    OMNI_AED_EVENT_MIXED   = 4,
} OmniAedEventKind;

/** A committed AED event from the overlap segmenter. Timestamps are seconds. */
typedef struct {
    float start;
    float end;
    OmniAedEventKind primary_kind;
    uint32_t kind_mask;
    float speech_confidence;
    float singing_confidence;
    float music_confidence;
    float confidence;
} OmniAedOnlineEvent;

/** A committed transcribable chunk from the overlap segmenter. */
typedef struct {
    float start;
    float end;
    int event_start_idx;
    int event_count;
} OmniAedOnlineSegment;

/** Return default AED overlap segmenter config. */
OMNIVAD_API OmniAedOverlapConfig omni_aed_overlap_config_default(void);

/** Create an AED overlap segmenter from a .omnivad bundle file. */
OMNIVAD_API OmniAedOverlapSegmenterHandle omni_aed_overlap_segmenter_create(
    const char* bundle_path,
    const OmniAedOverlapConfig* config,
    int* out_error
);

/** Create an AED overlap segmenter from an in-memory .omnivad bundle. */
OMNIVAD_API OmniAedOverlapSegmenterHandle omni_aed_overlap_segmenter_create_from_buffer(
    const void* data,
    int size,
    const OmniAedOverlapConfig* config,
    int* out_error
);

/**
 * Create a new segmenter that shares `handle`'s model weights, copies
 * `handle`'s config, and starts with fresh runtime state.
 *
 * No model is loaded: the clone references the same read-only weights as
 * `handle` (ref-counted), so a clone costs only its own runtime buffers. The
 * source may be destroyed before or after its clones; the weights are freed
 * when the last handle sharing them is destroyed. Each handle (source or clone)
 * must still be used by one thread at a time; different handles may run
 * concurrently.
 */
OMNIVAD_API OmniAedOverlapSegmenterHandle omni_aed_overlap_segmenter_clone(
    OmniAedOverlapSegmenterHandle handle,
    int* out_error
);

/**
 * Like omni_aed_overlap_segmenter_clone, but the new segmenter uses `config`
 * instead of `handle`'s config. Weights are shared with `handle`; runtime
 * state is fresh; `handle`'s own config is not touched.
 *
 * `config` is validated exactly as in create (OMNI_ERR_INVALID_ARG on a bad
 * value); NULL means omni_aed_overlap_config_default(), also as in create.
 * Typical use: keep one never-fed template handle per model and clone one
 * segmenter per session with that session's tuning.
 */
OMNIVAD_API OmniAedOverlapSegmenterHandle omni_aed_overlap_segmenter_clone_with_config(
    OmniAedOverlapSegmenterHandle handle,
    const OmniAedOverlapConfig* config,
    int* out_error
);

/** Ingest float audio [-1.0, 1.0]. Returned arrays must be freed with omni_free. */
OMNIVAD_API int omni_aed_overlap_segmenter_ingest(
    OmniAedOverlapSegmenterHandle handle,
    const float* audio_data,
    int num_samples,
    OmniAedOnlineSegment** out_segments,
    int* out_segment_count,
    OmniAedOnlineEvent** out_events,
    int* out_event_count
);

/** Ingest int16 PCM audio. Returned arrays must be freed with omni_free. */
OMNIVAD_API int omni_aed_overlap_segmenter_ingest_int16(
    OmniAedOverlapSegmenterHandle handle,
    const int16_t* audio_data,
    int num_samples,
    OmniAedOnlineSegment** out_segments,
    int* out_segment_count,
    OmniAedOnlineEvent** out_events,
    int* out_event_count
);

/** Run the final partial AED window when possible and emit pending segments. */
OMNIVAD_API int omni_aed_overlap_segmenter_flush(
    OmniAedOverlapSegmenterHandle handle,
    OmniAedOnlineSegment** out_segments,
    int* out_segment_count,
    OmniAedOnlineEvent** out_events,
    int* out_event_count
);

/** Reset buffered audio, probability timeline, and emitted segment state. */
OMNIVAD_API void omni_aed_overlap_segmenter_reset(OmniAedOverlapSegmenterHandle handle);

/** Destroy AED overlap segmenter and free all resources. */
OMNIVAD_API void omni_aed_overlap_segmenter_destroy(OmniAedOverlapSegmenterHandle handle);

/* -------------------------------------------------------------------------- */
/*  Chunking (segment list -> duration-bounded chunks)                         */
/* -------------------------------------------------------------------------- */

/**
 * Output of omni_merge_chunks(). One chunk bundles a contiguous slice of the
 * input segment array, capped by max_chunk_secs, with optional padding applied.
 */
typedef struct {
    float start;            /* chunk start in seconds (with pad_onset_secs, clamped >= 0) */
    float end;              /* chunk end in seconds (with pad_offset_secs)                */
    int   seg_start_idx;    /* index of first input segment included in this chunk   */
    int   seg_count;        /* number of input segments included                     */
} OmniChunk;

/**
 * Chunking strategy. Selects how omni_merge_chunks() packs segments into
 * duration-bounded chunks after the shared filter+merge preprocessing.
 *
 *   GREEDY        (default, backward-compatible)
 *     Sequentially append the next segment until it would exceed max_chunk_secs
 *     or its gap exceeds max_gap_secs. Predictable, fast, but split points may
 *     fall in the middle of a long pause.
 *     RECOMMENDED FOR fixed-length-input ASR (Whisper / whisperX, which
 *     pad to 30s anyway) — packs each chunk close to max_chunk_secs to
 *     minimize wasted padding.
 *
 *   LONGEST_GAP   (recursive, gap-aware)
 *     Recursively split at the LONGEST internal gap until BOTH constraints
 *     hold for every chunk: span <= max_chunk_secs AND no internal gap exceeds
 *     max_gap_secs. When no gap can be cut (single segment longer than
 *     max_chunk_secs), fall back to equal hard-split.
 *     RECOMMENDED FOR variable-length-input models (forced alignment,
 *     TTS, encoder-style ASR) — splits at natural pauses; no fixed-length
 *     padding required, so chunks of unequal length are fine.
 */
typedef enum {
    OMNI_CHUNK_GREEDY      = 0,
    OMNI_CHUNK_LONGEST_GAP = 1,
} OmniChunkMode;

/**
 * Configuration for omni_merge_chunks().
 *
 * Pipeline (both modes share Steps 1, 2, 5):
 *   1. Drop input segments whose duration < min_speech_secs.
 *   2. Pre-merge consecutive segments whose gap < min_silence_secs.
 *   3. Pack into chunks per `mode`. Both modes honor max_chunk_secs and
 *      max_gap_secs as hard constraints; they only differ in WHERE to cut.
 *      - GREEDY:      sequential append; split at the FIRST point that
 *                     would violate either constraint.
 *      - LONGEST_GAP: recursively split at the LONGEST internal gap until
 *                     every chunk satisfies both constraints.
 *   4. Hard-split any chunk still longer than max_chunk_secs into equal
 *      sub-chunks (handles single-segment-too-long for both modes).
 *   5. Apply pad_onset_secs / pad_offset_secs to each chunk's boundaries.
 */
typedef struct {
    float max_chunk_secs;    /* hard upper bound on chunk duration (seconds), > 0; pairs with VAD max_speech_frames */
    float max_gap_secs;      /* split if gap > this. INFINITY disables. Honored by both modes */
    float pad_onset_secs;    /* extend chunk start backward (seconds, clamped >= 0) */
    float pad_offset_secs;   /* extend chunk end forward (seconds) */
    float min_speech_secs;   /* drop segments shorter than this (seconds); pairs with VAD min_speech_frames */
    float min_silence_secs;  /* merge gaps shorter than this (seconds); pairs with VAD min_silence_frames */
    int   mode;              /* OmniChunkMode (default GREEDY for ABI compatibility) */
} OmniChunkConfig;

/**
 * Return the default chunking config.
 *
 * Defaults:
 *   max_chunk_secs   = 30.0      (matches Whisper 30s input window)
 *   max_gap_secs     = INFINITY  (disabled)
 *   pad_onset_secs   = 0.04
 *   pad_offset_secs  = 0.04
 *   min_speech_secs  = 0.0
 *   min_silence_secs = 0.20      (matches VAD min_silence_frames=20 @ 10ms shift)
 *   mode             = OMNI_CHUNK_GREEDY
 */
OMNIVAD_API OmniChunkConfig omni_chunk_config_default(void);

/**
 * Merge a sorted array of speech segments into duration-bounded chunks.
 *
 * Pure algorithm — does NOT depend on ncnn or any model. Safe to call from
 * any thread; no global state.
 *
 * Selects between two packing strategies via `config->mode`. Both modes
 * honor max_chunk_secs and max_gap_secs as hard constraints; they only differ in
 * WHERE to cut when forced to:
 *   OMNI_CHUNK_GREEDY      — sequential append; cuts at the FIRST point
 *                            that violates a constraint. Deterministic,
 *                            historical default.
 *   OMNI_CHUNK_LONGEST_GAP — recursive divide-and-conquer; cuts at the
 *                            LONGEST internal gap so the split lands on
 *                            the most natural pause. Falls back to equal
 *                            hard-split when a single segment alone
 *                            exceeds max_chunk_secs.
 *
 * @param segments      input array sorted by `start` (overlapping or
 *                      out-of-order is undefined behaviour)
 * @param num_segments  number of input segments (>= 0)
 * @param config        algorithm configuration; must have max_chunk_secs > 0
 * @param out_chunks    receives a malloc'd array (caller frees via omni_free).
 *                      On success and num_segments==0, *out_chunks==NULL and
 *                      *out_count==0.
 * @param out_count     receives chunk count
 * @return OMNI_OK, OMNI_ERR_NULL_POINTER, OMNI_ERR_INVALID_ARG,
 *         or OMNI_ERR_OUT_OF_MEMORY
 */
OMNIVAD_API int omni_merge_chunks(
    const OmniSegment*     segments,
    int                    num_segments,
    const OmniChunkConfig* config,
    OmniChunk**            out_chunks,
    int*                   out_count
);

/* -------------------------------------------------------------------------- */
/*  Memory management                                                         */
/* -------------------------------------------------------------------------- */

/** Free memory allocated by any detect function. Safe to call with NULL. */
OMNIVAD_API void omni_free(void* ptr);

/** Return a human-readable string for an error code. */
OMNIVAD_API const char* omni_error_string(int error_code);

#ifdef __cplusplus
}
#endif

#endif /* OMNIVAD_H */
