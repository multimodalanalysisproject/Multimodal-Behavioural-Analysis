# Check A2: audio content verification protocol (proposal)

> **Status: PROPOSED, PENDING INDEPENDENT REVIEW.** Written 2026-12-21. Nothing here has been implemented or run. **No real recording has been read for A2**; the only real-data facts used are the A1 header summary and the A4 trimming spans, both already published.
>
> Proposed-constants fingerprint: SHA-256 of the canonical JSON in Appendix A (`json.dumps(obj, sort_keys=True)`) = `1c03224ca3bf581ac72a46a1d788095b1c09f383ea454cd03e13f2f0c2711cc7`. The implementation must reproduce this value in a pinned test. Any change made in review produces a new value, which is recorded in §11.

Related: [MULTITPC_VERIFICATION_PROTOCOL.md §5](MULTITPC_VERIFICATION_PROTOCOL.md#5-audio-and-synchronization-i-1-i-2) (where check A2 is defined), [AUDIO_ALIGNMENT_REPORT.md](AUDIO_ALIGNMENT_REPORT.md) (A1 headers, A4 spans).

## 1. Existing requirements vs new proposals

Everything the protocol currently says about A2 is this one row:

| Check | Method | Warning | Exclude |
|---|---|---|---|
| A2 Content | Digital silence, clipping, duplicated audio across the three slots | Clipping above 1% of samples | Empty or duplicated track |

Other protocol rules that apply: thresholds are provisional until reviewed against the data, then frozen before training (§1); when evidence is missing or contradictory, the conservative option applies (§1); raw files are never modified.

In this document, **[P]** marks the existing protocol requirements above. **[N]** marks a new definition or rule proposed here, which needs approval.

| Topic | [P] existing | [N] proposed here |
|---|---|---|
| Empty track | Exclude | Mathematical definition (§4.1). A "near-empty" review flag. Session-level consequence (D-A2-1). |
| Digital silence | Measured; no threshold | Definition, share, run statistics. Report only, no threshold (D-A2-3). |
| Clipping | Warning above 1% of samples | Full-scale definition, per-channel share, max over channels, exact boundary, flat-top diagnostic (§4.3) |
| Duplicates across the 3 slots | Exclude a duplicated track | Exact definition on decoded samples. Channel-level and segment-level variants. Session-level consequence (D-A2-1, D-A2-4). |
| Near-duplicates | — | Manual-review flag only, never automatic exclusion (§4.5) |
| Stereo channels | — | Independent per-channel inspection, report and flags (§4.6) |
| Full file vs A4 span | — | Both reported; decisions on the full file (D-A2-2) |
| Cross-session duplicates | — (protocol scope is within session) | Reported separately, no automatic exclusion (§4.8) |

## 2. Inputs and notation

- **Files:** the 69 Multi-TPC files `Data/Audio/<date>/Session_s_PC_n_audio.wav`, in 23 sessions × 3 slots. All sessions are examined, including excluded ones, so the report is complete. From A1: 63 are 48 kHz stereo and 6 (02-11-2022) are 16 kHz mono, all 16-bit integer PCM (format tag 1). Durations are 236–1,153 s.
- **One file:** the header gives sample rate *r*, channel count *C*, and frame count *N* = data-chunk bytes / block_align. Its samples are integer codes *x*[*n*, *c*] ∈ [−32768, 32767] for *n* = 0…*N*−1 and *c* = 0…*C*−1. They are decoded as **integers** (`dtype="int16"`), never as floats, so full-scale and zero tests are exact.
- **Span:** a span *S* = [*a*, *b*) of frames. The **full file** is [0, *N*). The **A4 span** is `trim_boundaries.audio_samples[slot]` = [first, end_exclusive) from `multi_tpc_audio_alignment.json`, used exactly as recorded. It exists only for A4-verified sessions; for the others it is reported as N/A. |*S*| = *b* − *a*.
- **Ratios:** all are computed with exact integer arithmetic. *k* > *p*·|*S*| with *p* = 1/100 is tested as 100·*k* > |*S*|.

**Reviewer note on the A4 span.** A4 computes `end_exclusive = ⌊F·r/60⌋`. Under A4's own frame mapping (sample *i* belongs to frame ⌊60*i*/*r*⌋), the samples of frames < *F* are *i* < ⌈*F*·*r*/60⌉. At 48 kHz the two are equal, because *F*·48000/60 is an integer. At 16 kHz A4's span is one sample shorter (02-11-2022 S2: 8,923,733 vs 8,923,734). A2 uses A4's recorded value as the single source of truth and does not change A4. The difference is one sample in one excluded session; it is listed for review (checklist item 12).

## 3. Processing model (memory-efficient, read-only)

- **Read-only access.** Files are opened read-only (`soundfile.SoundFile(path, "r")`, and `open(path, "rb")` for hashing). Nothing is ever written under the raw-data directory. The only output is `data/metadata/verification/multi_tpc_audio_content.json`, with aggregate numbers only and no audio.
- **Blocks.** Each file is read sequentially in blocks of *B* = 262,144 frames as int16, about 1 MiB for a stereo block. Every statistic in §4.1–4.3, 4.6 and the per-frame envelope is a running accumulator: counts, sums, sums of squares, cross-products, a min and max, and an incremental SHA-256. Total memory is O(*B*·*C*) per file, independent of file length. The three slots of a session are read in lockstep, block by block, for the exact-duplicate comparisons, so at most three blocks are held at once.
- **Runs across block boundaries.** Silence, clipping and flat-top runs are tracked by a carried state (current run value and length) that continues into the next block. A run that ends exactly at a block boundary, or spans several blocks, is counted once with its full length. Tests cover this.
- **Spans.** A block is split at *a* and *b* where needed, and each span keeps its own accumulators, so the full file and the A4 span are computed in the same single pass.
- **Near-duplicate chunks** (§4.5) are read by seeking: 10 s plus a 1 s margin on each side per chunk, at most 24–40 chunks per pair.
- **Envelopes** (§4.5, §4.8) are 60 Hz log-energy series, the same mapping as A4. They take about 0.55 MB per file at float64 and are held for the cross-session step only, about 38 MB for 69 files.
- **Integrity check.** Each file's SHA-256 and modification time are recorded before and after the run. Any change aborts the run with an error, and a test asserts it on synthetic files.
- **Unsupported or inconsistent files.** A file whose format is not 16-bit integer PCM, or whose decoded frame count differs from the header's *N*, is reported as `unsupported` or `inconsistent` and escalated to A1 review. A2 measures nothing else on it.

## 4. Measurements

### 4.1 Empty audio

- **Empty** [P exclude, N definition] if *N* = 0, or *x*[*n*, *c*] = 0 for every *n*, *c* in the full file.
- **Boundaries:**
  - a file with a single non-zero sample is not empty (its silence share is then reported near 100%);
  - empty is decided on the full file only;
  - an A4 span that happens to be all zero is reported, but is not "empty".
- **Near-empty** [N, review flag only]: not empty, but max |*x*| ≤ 4 codes over the full file, which is below about −78 dBFS. A dither-only or disconnected microphone would look like this. Comparing |*x*| with 4 uses int32 arithmetic, so |−32768| is safe.

### 4.2 Digital silence (report only)

- A frame *n* is **silent** iff *x*[*n*, *c*] = 0 for all *c*.
- Silence share σ(*S*) = #{silent *n* ∈ *S*} / |*S*|, undefined if |*S*| = 0.
- A **silent run** is a maximal run of consecutive silent frames. Reported for each span:
  - σ;
  - the number of runs;
  - the longest run in seconds and its start time;
  - the count and total duration of runs ≥ 1.0 s.
- Isolated zero samples occur naturally at zero crossings, so σ alone is not evidence of dropouts. Runs of at least 1 s are the dropout indicator.
- **Boundaries:**
  - a run of exactly 1.0 s (*r* frames) counts as ≥ 1 s;
  - a run touching the span edge is truncated to the span and marked `touches_edge`;
  - per-channel silence (a channel at zero regardless of the other) is reported in §4.6.
- **No threshold [P].** The protocol sets no warning or exclusion level for silence short of "empty". Whether to add one is decision D-A2-3; the proposal is to report only.

### 4.3 Clipping (full scale)

- A sample is **clipped** iff *x*[*n*, *c*] ∈ {−32768, +32767}.
- Per-channel share κ_c(*S*) = #{*n* ∈ *S* : *x*[*n*, *c*] clipped} / |*S*|.
- File share κ(*S*) = max_c κ_c(*S*) [N]. The maximum is used, not the pooled mean, so that one clipped channel of a stereo file is not diluted by a clean one.
- **Warning** [P] iff κ(full file) > 1/100, tested as 100·max_c *k*_c > *N*. **Exactly 1% does not warn**, consistent with "above".
- **Reported for each span and channel:**
  - *k*_c;
  - κ_c;
  - the number of clip events (maximal runs of consecutive clipped samples in one channel);
  - the longest event;
  - counts at the negative and positive limits separately.
- **Flat-top diagnostic** [N, report only]: runs of ≥ 3 consecutive identical non-zero samples whose |*x*| equals that channel's maximum |*x*| in the span, if that maximum is below full scale. This catches clipping by an analogue stage or limiter below digital full scale, which the full-scale rule cannot see. It is report-only because quiet steady signals also produce short flat runs.
- **Boundaries:**
  - a −32768 sample counts as clipped even if isolated;
  - a file at κ = 1% exactly is not warned;
  - 16 kHz mono files use the same codes, since they are also 16-bit;
  - the warning is decided on the full file, and the A4-span value is reported.

### 4.4 Exact duplicates across the three slots of a session

For slots *i* ≠ *j* of the same session, with frame counts *N_i*, *N_j*:

1. **File-level exact duplicate** [P exclude, N definition]:
   - *r_i* = *r_j*, *C_i* = *C_j* and *N_i* = *N_j*;
   - there is a channel permutation π such that *x_i*[*n*, *c*] = *x_j*[*n*, π(*c*)] for all *n*, *c*.

   It is decided on decoded samples, so two files with different header chunks (for example a LIST chunk) but identical audio are still duplicates. Byte identity of the whole file is reported separately. As a quick filter, a SHA-256 of each channel's decoded int16 stream is computed during the block pass. Equal hashes are then confirmed by a second, lockstep sample comparison, so no decision rests on a hash alone.
2. **Channel-level exact duplicate** [N, review flag]: a channel of *i* equals a channel of *j* over the full common length, but not the whole file.
3. **Segment-level identity** [N, review flag]:
   - the full file is divided into aligned 1 s blocks *k* (frames [*k r*, (*k*+1)*r*), with the last partial block ignored);
   - a block of *i* and the block at the same position in *j* are compared only if **neither is all-zero**, because identical digital silence is not evidence of copying;
   - the number and positions of identical non-silent blocks are reported.

   Independent microphones essentially never produce bit-identical non-silent seconds, so any such block is flagged.
- **Boundaries:**
  - files of different length cannot be file-level duplicates, but are still compared at channel and segment level over the common prefix;
  - files of different rate or channel count within a session are reported as `format_mismatch`, with no exact comparison, and go to the near-duplicate check (§4.5);
  - a pair of empty files is reported as empty, not as duplicates.
- **Consequence** (D-A2-1, proposed): a file-level exact duplicate in a session excludes **the whole session**. The protocol says "duplicated track", but which slot is the copy cannot be determined, and Task C relates every slot's speaking labels to the others. This is the conservative reading (§1).

### 4.5 Near-duplicates (manual-review flag only)

This catches a copy that has been re-encoded, resampled, gain-changed or slightly shifted. It **never excludes automatically**: a flagged pair goes to a reviewer, who records the decision.

**How crosstalk differs from a duplicate.** Every head-worn microphone also picks up the other two speakers (A4 relies on this crosstalk). A genuinely separate track differs from a copy in three ways that A2 measures:
1. **Level asymmetry follows the speaker.** On slot *i*'s microphone, speaker *i* is much louder than the others, and the reverse holds on slot *j*'s. The per-frame level difference between the two tracks therefore swings by many dB as the turn passes. In a copy the level ratio is constant, apart from any fixed gain.
2. **Waveform coherence is partial.** Crosstalk reaches another microphone through a different acoustic path, with reflections, distance and microphone response, and with that microphone's own speaker and noise added. The broadband waveforms correlate only partly and unevenly across chunks. A copy correlates near 1 in every active chunk, at one constant lag.
3. **Common-mode artefacts are removed before comparison.** Mains hum, DC offset and identical digital silence are shared by unrelated tracks. A high-pass filter and an activity floor stop them from producing high correlation.

**Measurements for each pair *i*, *j* in a session:**

- **Mono reference.** *m*[*n*] = mean over *c* of *x*[*n*, *c*] / 32768. If the pair's rates differ, the higher rate is polyphase-resampled to the lower one for this test only.
- **Chunks.**
  - *K* = max(24, ⌈duration/30 s⌉) chunks of 10 s, centred evenly over the common duration and at most 30 s apart. This is the same sampling as A4.
  - Each chunk is read with a 1 s margin and high-passed (4th-order Butterworth at 80 Hz, zero-phase within the chunk; this is offline verification, so causality does not matter).
  - A chunk is **active** only if both tracks' RMS in it exceeds −60 dBFS.
- **Chunk coherence.** ρ_k = max over |τ| ≤ 1 s of the normalised cross-correlation (Σ *m_i*[*t*+τ]·*m_j*[*t*]) / √(Σ *m_i*² · Σ *m_j*²) over the chunk, computed with an FFT. τ_k is the arg-max. It is reported for each active chunk.
- **Level-ratio stability.**
  - From the 60 Hz envelopes, *D* = log10(*E_i*[*f*] / *E_j*[*f*]) × 10, in dB, over frames *f* where both energies are above −60 dBFS.
  - Its standard deviation *s_D* is reported, together with the number of such frames (at least 30 s needed, otherwise N/A).
  - A copy with a fixed gain gives *s_D* ≈ 0. Turn-taking with crosstalk gives large *s_D*.
- **Flag** (review only) if the pair has ≥ 24 active chunks and any of these holds:
  - (a) the median of ρ_k ≥ 0.90;
  - (b) at least 50% of active chunks have ρ_k ≥ 0.95;
  - (c) *s_D* ≤ 1.5 dB.

  τ_k across chunks is reported so a reviewer can see whether a flagged pair has one constant lag (copy-like) or a scattered one.
- **Boundaries:**
  - fewer than 24 active chunks → `insufficient_activity`, reported and not flagged;
  - at ρ = 0.95 exactly, the chunk counts toward (b);
  - at *s_D* = 1.5 dB exactly, the pair is flagged;
  - exact duplicates from §4.4 are also flagged here, which is expected.
- **Optional, not a flag criterion** [N]: the same *s_D* restricted to frames where the speaking labels say only *i* or only *j* talks, shown to the reviewer. It is left out of the flag rule so that A2 does not depend on the labels.

### 4.6 Stereo channels (independent inspection)

For *C* = 2, each channel is treated as a track in its own right, and every per-channel measure from §4.1–4.3 is reported.

The pair (L, R) is also measured over the full file and the A4 span:

| Measure | Definition | Use |
|---|---|---|
| Dual-mono | L[*n*] = R[*n*] for all *n* | Informational |
| Polarity-inverted | L[*n*] = −R[*n*] for all *n*, using int32 so that −(−32768) does not overflow | Review flag |
| Dead channel | One channel is all-zero, the other is not | Review flag. A4 and later mixdowns average the channels, so a dead channel halves the amplitude (−6 dB). |
| Inter-channel correlation | Pearson *r* over the span from running sums Σ L, Σ R, Σ L², Σ R², Σ LR (int64 or float64) | Informational |
| Level difference | 10·log10(Σ L² / Σ R²) dB | Informational |
| DC offset per channel | mean *x* / 32768 | Informational |

Mono files: N/A. A file-level duplicate (§4.4) allows channel permutation, so swapped L/R copies are still found.

### 4.7 Full file and A4 span

- Every measure in §4.1–4.3 and §4.6 is reported for both spans. The decision basis is **the full file** (D-A2-2), because the check is about the released file.
- The A4 span shows whether a problem lies inside the stretch that will actually be used. For example, clipping confined to the cut-off end would be visible as a full-file warning with a clean A4 span.
- Sessions without an A4 span (12-15-2021 S1, 01-28-2022 S2 and S4, 02-11-2022 S3) report N/A for it.

### 4.8 Cross-session duplicates (report only)

Scope [N]: outside the protocol's "across the three slots". It is added because 02-11-2022 S2's gaze files are byte-identical to 01-28-2022 S2's, so copied audio across sessions is a plausible fault. Results are **reported separately and never exclude automatically**. Any action needs a reviewed decision.

1. **Exact.** For files of the same format, equal decoded-channel SHA-256 confirmed by sample comparison, as in §4.4. Also identical non-silent 1 s blocks, found through a hash index of every file's aligned 1 s blocks. This finds whole or block-aligned partial copies at any position, but not copies shifted by a fraction of a block; those are left to the envelope test below.
2. **Envelope.**
   - For every pair of files from different sessions, 69·66/2 = 2,277 pairs, compute the normalised cross-correlation of the 60 Hz log-energy envelopes (the A4 mapping, rate-independent, so 16 kHz and 48 kHz files can be compared).
   - Lags are taken over the full overlap, with at least 60 s of overlap.
   - Flag if the peak *r* ≥ 0.90 and the peak is clear: at least 1.5 times the largest value more than 10 s away, the same clarity rule as A4 and A5.
- The report lists every flag with its lag and overlap. Pairs of slots across sessions are expected to correlate weakly through shared room noise, which is why the clarity rule is required.

## 5. Status per file and per session (proposed)

| Level | Condition | Status |
|---|---|---|
| File | `unsupported` or `inconsistent` | escalate to A1 review (no A2 status) |
| File | Empty (§4.1) | **exclude** [P] |
| File | κ > 1% (§4.3) | **warning** [P] |
| File | Near-empty, dead channel, polarity-inverted, channel- or segment-level identity, near-duplicate flag | **review** [N]; never excludes by itself |
| File | Otherwise | pass |
| Session | Any slot empty, or any file-level exact duplicate pair | **exclude** (D-A2-1) [P + N] |
| Session | Any file warning | warning |
| Session | Any review flag | review, pending a recorded reviewer decision |
| Cross-session | Any flag | listed separately; no status change |

A2 status combines with A1, A3–A6 as in protocol §3. An A2 exclusion would remove a session from the eligible pool and change the fold counts (D7, provisional under D9). No A2 outcome changes an A4 or A5 result.

## 6. Synthetic test scenarios (for the implementation)

All test files are generated in a temporary directory and never under the raw-data path. Unless stated, each scenario runs at **48 kHz stereo** and at **16 kHz mono**.

| # | Scenario | Expected |
|---|---|---|
| 1 | Speech-like noise bursts with pauses, normal level | pass; silence share small; no flags |
| 2 | *N* = 0 (header only) | empty → exclude |
| 3 | All zero | empty → exclude |
| 4 | All zero except one sample | not empty; σ ≈ 1; longest run reported |
| 5 | Max \|*x*\| = 4 / 5 | near-empty flag / no flag |
| 6 | Zero run of exactly 1.0 s, and of 1.0 s − 1 frame | counted / not counted as a ≥ 1 s run |
| 7 | Zero run spanning a block boundary (and several blocks) | one run, full length |
| 8 | Clipping at 0.5%, exactly 1% (100·*k* = *N*), and 1% + 1 sample | no warning / no warning / warning |
| 9 | Stereo with one channel clipped at 2%, the other clean | warning (max over channels = 2%) |
| 10 | Isolated −32768 samples only | counted as clipped |
| 11 | Soft-limited at 30,000 with flat tops | no clipping; flat-top diagnostic reported |
| 12 | Slot 2 byte-identical to slot 1 | file-level duplicate → session exclude |
| 13 | Same samples, different header (extra LIST chunk) | file-level duplicate; byte identity false |
| 14 | Stereo copy with L/R swapped | file-level duplicate (permutation) |
| 15 | One channel copied between slots, the other different | channel-level flag; not a file duplicate |
| 16 | 30 s of slot 1 pasted into slot 2 at the same position | segment-level flag (≈ 30 blocks) |
| 17 | Both slots silent over the same 10 s | no segment flag (silent blocks skipped) |
| 18 | Slot 2 = slot 1 × 0.5 + ±1 LSB noise, shifted 12 ms | near-duplicate flag: ρ ≈ 1, *s_D* ≈ 0, constant τ |
| 19 | Slot 2 = slot 1 resampled 48→44.1→48 kHz | near-duplicate flag |
| 20 | **Realistic crosstalk:** three speakers taking turns; each microphone = own speaker + others attenuated 12–20 dB, delayed 1–3 ms, filtered by different random room responses, plus independent noise | **no** near-duplicate flag; *s_D* large; ρ well below 0.9 |
| 21 | Crosstalk + identical mains hum (50 Hz) and DC offset on all slots | no flag (high-pass and activity floor) |
| 22 | Mostly silent pair (< 24 active chunks) | `insufficient_activity`, no flag |
| 23 | Dual-mono stereo; polarity-inverted stereo (including −32768); dead right channel | informational / flag / flag |
| 24 | Two sessions, one slot copied across sessions (exact), and one copied at 16 kHz from a 48 kHz original | cross-session exact flag / envelope flag; no status change |
| 25 | Session with one 16 kHz and two 48 kHz slots | `format_mismatch`; near-duplicate test after resampling |
| 26 | Header frame count ≠ decoded frames; 24-bit file | `inconsistent` / `unsupported` |
| 27 | A4 span shorter than the file, with clipping only after the span end | full-file warning; A4 span clean |
| 28 | Integrity | SHA-256 and modification time of every input unchanged after the run; nothing written outside the output path |
| 29 | Fingerprint | constants reproduce `1c03224c…1cc7` |
| 30 | Block size | results identical with *B* = 262,144 and with *B* = 1,000, which forces many boundaries |

Scenario 20 carries the most weight: it is the evidence that normal crosstalk is not flagged. Its parameters (attenuation, delays, room responses) are fixed in the test, and the reviewer should judge whether they are realistic (checklist item 7).

## 7. What A2 cannot show

- **Clipping below full scale** is caught only as a report-only flat-top pattern. Distortion from analogue overload or a limiter can pass.
- **Silence has no threshold.** Long dropouts are reported, not judged.
- **Near-duplicate thresholds (0.90, 0.95, 1.5 dB) are proposals based on reasoning about the signals.** No real data was used to set them, and none should be inspected before they are fixed. They only flag pairs for review, so an error costs reviewer time, not data.
- **Cross-session envelope matching** can miss copies with heavy processing, and may flag recordings of the same room or noise floor. That is why it is report-only.
- **A2 says nothing about synchronisation** (A4, A5) or label accuracy (§6 manual check).

## 8. Proposed decisions for approval

| # | Decision | Proposal |
|---|---|---|
| D-A2-1 | Consequence of an empty slot or a file-level exact duplicate | Exclude the **session** (conservative; the copied slot cannot be identified) |
| D-A2-2 | Decision basis | Full file; A4 span reported alongside |
| D-A2-3 | Digital silence | Report only (share, runs ≥ 1 s, longest run); no threshold |
| D-A2-4 | Channel-level and segment-level identity | Review flag, not automatic exclusion |
| D-A2-5 | Clipping definition | Samples at −32768 or +32767; per-channel share; **max over channels**; warning iff > 1% (exactly 1% passes) |
| D-A2-6 | Near-duplicate flag | Median ρ ≥ 0.90, or ≥ 50% of active chunks at ρ ≥ 0.95, or *s_D* ≤ 1.5 dB, with ≥ 24 active chunks; **review only** |
| D-A2-7 | Near-empty | max \|*x*\| ≤ 4 codes → review flag |
| D-A2-8 | Stereo | Per-channel measures; dead channel and polarity inversion → review; dual-mono informational |
| D-A2-9 | Cross-session duplicates | In scope as a **separate report**; never automatic exclusion |
| D-A2-10 | A4 span source | Use A4's recorded sample spans unchanged; note the one-sample 16 kHz rounding (§2) for A4's owner |
| D-A2-11 | Excluded sessions | Run A2 on all 23 sessions for completeness; statuses of already-excluded sessions do not change |

## 9. Independent review checklist

1. Does §1 correctly separate what the protocol already requires from what is new?
2. Is the empty definition (all-zero or *N* = 0) right, and is near-empty (≤ 4 codes) a useful flag?
3. Is reporting silence without a threshold acceptable (D-A2-3), or should a dropout rule be fixed now, before any data is seen?
4. Is "max over channels" the right reading of "clipping above 1% of samples"? Is the strict boundary (exactly 1% passes) acceptable?
5. Is session-level exclusion for an empty or duplicated slot (D-A2-1) the right consequence?
6. Are exact duplicates correctly defined on decoded samples, with channel permutation, and confirmed beyond hash equality?
7. Is the crosstalk model in scenario 20 realistic enough to show that the near-duplicate flag does not fire on genuine tracks? Are the thresholds acceptable as review triggers?
8. Are the high-pass (80 Hz) and activity floor (−60 dBFS) adequate protection against hum, DC and silence?
9. Is the stereo inspection complete, and are dead channels and polarity inversion the right flags?
10. Is it acceptable to include cross-session duplicates, report-only, beyond the protocol's within-session scope?
11. Is the block-based design (§3) sound: carried runs, single pass for both spans, lockstep comparison, bounded memory?
12. Is it acceptable to use A4's recorded spans as-is, given the one-sample rounding difference at 16 kHz?
13. Do the 30 synthetic scenarios cover the boundary conditions, including 48 kHz stereo and 16 kHz mono?
14. Is the read-only guarantee and integrity check sufficient to protect the raw WAV files?

## 10. Next steps after approval

1. Record the reviewer, date and any changed constants in §11, and recompute the fingerprint.
2. Implement `ml/src/mba_ml/data/audio_content.py` and `ml/tests/test_audio_content.py` (scenarios in §6, fingerprint pinned).
3. Run tests and lint.
4. Run A2 on the real files (read-only). Write AUDIO_CONTENT_REPORT.md. Update protocol §3 and §9.

## 11. Review record

*None yet.*

## Appendix A. Proposed constants (canonical JSON, fingerprinted)

```json
{
  "check": "A2 audio content",
  "status": "proposed; pending independent review",
  "date": "2026-12-21",
  "supported_format": {"format_tag": 1, "bits_per_sample": 16, "channels": [1, 2]},
  "full_scale_codes": [-32768, 32767],
  "clip_warning_share_exclusive": "1/100",
  "clip_share_aggregation": "max over channels",
  "near_empty_max_abs_code": 4,
  "silence_run_report_s": 1.0,
  "plateau_min_run_samples": 3,
  "block_frames": 262144,
  "segment_block_s": 1.0,
  "near_duplicate": {
    "chunk_s": 10.0, "max_chunk_spacing_s": 30.0, "min_chunks": 24, "max_lag_s": 1.0,
    "highpass_hz": 80.0, "highpass_order": 4, "chunk_active_min_dbfs": -60.0,
    "rho_duplicate": 0.95, "flag_share_of_chunks": 0.5, "flag_median_rho": 0.9,
    "envelope_fps": 60, "envelope_active_min_dbfs": -60.0, "min_active_s": 30.0,
    "flag_level_ratio_sd_db": 1.5
  },
  "cross_session": {
    "exact": "PCM SHA-256 equality and identical non-silent 1 s blocks",
    "envelope_fps": 60, "min_overlap_s": 60.0, "flag_r": 0.9, "clear_min_ratio": 1.5,
    "background_exclusion_s": 10.0, "automatic_exclusion": false
  },
  "decision_basis": "full file; A4-trimmed span reported",
  "trimmed_span_source": "A4 trim_boundaries.audio_samples, used as recorded"
}
```

SHA-256 of `json.dumps(<this object>, sort_keys=True)` = `1c03224ca3bf581ac72a46a1d788095b1c09f383ea454cd03e13f2f0c2711cc7`.
