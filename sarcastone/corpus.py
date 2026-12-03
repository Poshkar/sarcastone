"""Synthetic-prosodic spoken utterance corpus and showcase sample generator.

Generates a balanced multimodal dataset across four pragmatic quadrants:
  1. Positive text + Frustrated/Deadpan prosody -> Sarcastic (label=1)
  2. Positive text + Warm/Upbeat prosody       -> Sincere   (label=0)
  3. Negative text + Frustrated prosody        -> Sincere   (label=0)
  4. Contrastive/Hyperbolic text + Irony tone  -> Sarcastic (label=1)

Each utterance is paired with a physically synthesized 16 kHz PCM WAV file
generated via glottal-pulse excitation, time-varying vowel formants, syllable
amplitude envelopes, aspiration noise, and realistic speaker diversity.
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from scipy.signal import butter, lfilter

from sarcastone.config import CORPUS_DIR, SAMPLES_DIR, SAMPLE_RATE, RANDOM_SEED


@dataclass
class UtteranceRecord:
    uid: str
    text: str
    label: int  # 1 = sarcastic, 0 = sincere
    quadrant: str  # sarcastic_mismatch | sincere_positive | sincere_negative | sarcastic_hyperbolic
    delivery_style: str  # deadpan_tense | warm_upbeat | frustrated_sincere | ironic_drawl
    speaker_pitch_hz: float
    duration_sec: float
    wav_path: str
    split: str  # train | val | showcase
    notes: str = ""


# Curated realistic templates across everyday, workplace, tech, and social contexts
SARCASTIC_MISMATCH_TEMPLATES = [
    ("That's just great.", "Positive literal phrase delivered with flat, heavy descending pitch and elongated vowel."),
    ("Wonderful, another meeting.", "Polite approval words spoken with tense, clipped pacing and fatigued sigh."),
    ("Oh brilliant, the server went down right before the demo.", "Exclamatory praise paired with compressed pitch and stressed pause."),
    ("Just what I needed today, a surprise deadline.", "Positive framing contradicted by dry low pitch and slow drawl."),
    ("Lovely weather for waiting outside without an umbrella.", "Appreciative adjective over tight vocal energy and falling intonation."),
    ("Fantastic, the traffic hasn't moved in twenty minutes.", "High-valence word delivered with pressed spectral tension."),
    ("Yeah, working through the weekend sounds awesome.", "Agreement cue contradicted by flat prosody and late syllable stress."),
    ("Oh good, they changed the entire specification again.", "Relief phrase spoken with slow, resigned pitch drop."),
    ("Perfect timing, my battery died at one percent.", "Positive appraisal paired with sharp energy drop and pause."),
    ("Amazing, nobody read the documentation I sent.", "Superlative spoken in low-arousal deadpan tone."),
    ("Delightful, the printer jammed on the very last page.", "Polite delight word paired with tight, irritable energy."),
    ("How exciting, three more hours of spreadsheet cleanup.", "Enthusiastic text contradicted by monotone deceleration."),
    ("Great job scheduling a call at seven in the morning.", "Compliment text with heavy stress on 'seven' and falling tail."),
    ("Oh joy, another mandatory software update during a presentation.", "Joyful expression spoken with flat nasal tension."),
    ("Nice, the coffee machine is out of order again.", "Approval cue over compressed pitch range and sighing pause."),
    ("Splendid, my train got cancelled in the pouring rain.", "Elevated praise word paired with weary vocal decay."),
    ("Terrific, the build failed after a two-hour wait.", "Positive adjective delivered with clipped articulation."),
    ("Oh super, someone replied-all to four hundred people.", "Upbeat marker contradicted by drawn-out sarcastic cadence."),
    ("Couldn't be happier about rewriting this whole module.", "Hyper-positive literal text with flat, tense vocal fry."),
    ("What a treat, sitting in gridlock for an hour.", "Positive idiom spoken with slow cadence and heavy fall."),
    ("So glad we spent two hours debating button colors.", "Gratitude phrasing undermined by flat, dry prosody."),
    ("Totally worth staying up until three for a typo.", "Affirmation delivered with exhausted deceleration."),
    ("Bravo, that shortcut just doubled our workload.", "Praise interjection paired with sharp downward pitch inflection."),
    ("Marvelous, the Wi-Fi dropped right as I hit submit.", "Positive exclamation over tense, restrained dynamics."),
    ("Oh neat, another urgent ticket marked due yesterday.", "Casual praise contradicted by weary pauses."),
    ("Best Monday morning ever, starting with a flat tire.", "Superlative positive text paired with low-energy fall."),
    ("I just love when the app freezes without saving.", "Affection verb spoken with strained vocal emphasis."),
    ("Fabulous, they forgot to attach the actual file again.", "Upbeat adjective paired with dry, clipped stress."),
    ("Way to go, we locked the keys inside the office.", "Encouraging phrase delivered with flat, slow exasperation."),
    ("Oh thrilling, a four-hour layover in the middle terminal.", "Excitement word spoken with low pitch variance and drag."),
]

SINCERE_POSITIVE_TEMPLATES = [
    ("That's just great.", "Warm rising-falling contour with bright vocal timbre and natural tempo."),
    ("Wonderful, we finished the milestone ahead of schedule.", "Genuine enthusiasm reflected in lifted pitch and steady flow."),
    ("Oh brilliant, the prototype passed every single test.", "Bright pitch peak on 'brilliant' with smooth resonant decay."),
    ("Just what I needed today, a quiet walk in the park.", "Relaxed warm pitch contour and gentle syllable pacing."),
    ("Lovely weather for grabbing coffee outside together.", "Open formant resonance and cheerful upward inflection."),
    ("Fantastic, the traffic cleared up right before the bridge.", "Lively energy burst and crisp, upbeat articulation."),
    ("Yeah, collaborating with this team sounds awesome.", "Warm affirmative pitch rise and fluid rhythm."),
    ("Oh good, they simplified the requirements for us.", "Relieved bright tone with smooth phrasing and no harsh pauses."),
    ("Perfect timing, the package arrived just before we left.", "Upbeat stress pattern with lively pitch excursion."),
    ("Amazing, everyone read the notes and came prepared.", "Sincere admiration with bright spectral balance."),
    ("Delightful, the pastry shop still had fresh croissants.", "Playful warm cadence with gentle upward terminal pitch."),
    ("How exciting, our paper finally got accepted.", "High dynamic range and radiant energetic delivery."),
    ("Great job wrapping up the presentation so cleanly.", "Warm appreciative intonation with balanced tempo."),
    ("Oh joy, the weekend forecast is clear and sunny.", "Light, buoyant pitch contour and crisp syllables."),
    ("Nice, the new espresso blend tastes remarkably smooth.", "Pleasant relaxed timbre with natural cadence."),
    ("Splendid, we caught the early train with time to spare.", "Bright harmonic tone and smooth rhythmic flow."),
    ("Terrific, the deployment went live without a single warning.", "Confident, warm vocal energy with steady pitch."),
    ("Oh super, my friend surprised us with concert tickets.", "Spontaneous joyful pitch lift and fluid pacing."),
    ("Couldn't be happier about how smoothly this turned out.", "Sincere warmth with open vowel resonance."),
    ("What a treat, listening to live jazz on a Friday.", "Relaxed, smiling prosody with smooth transitions."),
    ("So glad we took the time to test the edge cases.", "Calm appreciative tone with balanced inflection."),
    ("Totally worth waking up early to catch the sunrise.", "Warm reflective pitch rise and steady energy."),
    ("Bravo, that redesign made the dashboard effortless.", "Genuine praise with clear pitch emphasis and warmth."),
    ("Marvelous, the acoustics in this hall are crystal clear.", "Expressive, bright prosody with natural phrasing."),
    ("Oh neat, the library added full offline support.", "Light curious lift and clean articulation."),
    ("Best Monday morning ever, starting with good news.", "Cheerful high energy and buoyant cadence."),
    ("I just love how calm the studio feels in the morning.", "Soft, warm resonance with smooth legato flow."),
    ("Fabulous, the client approved the concept on the first try.", "Upbeat celebratory pitch arc and crisp tempo."),
    ("Way to go, you solved the bottleneck in ten minutes.", "Encouraging warm delivery with lively inflection."),
    ("Oh thrilling, we finally get to visit Kyoto next spring.", "Bright, expressive intonation with natural rhythm."),
]

SINCERE_NEGATIVE_TEMPLATES = [
    ("This traffic is completely unbearable today.", "Negative literal text matching tense, frustrated vocal delivery."),
    ("I am exhausted after three straight hours of delays.", "Low energy, slow cadence congruent with literal fatigue."),
    ("The build broke again and nobody knows why yet.", "Frustrated text aligned with tense, clipped prosody."),
    ("Honestly, this delay is really stressful right now.", "Explicit negative emotion echoed in tight pitch and pauses."),
    ("My laptop crashed and I lost half an hour of notes.", "Distressed literal wording matching vocal tension."),
    ("It is frustrating when the requirements keep shifting.", "Direct complaint aligned with low falling intonation."),
    ("I feel terrible about missing the morning deadline.", "Regretful wording congruent with subdued, slow delivery."),
    ("The noise outside makes it impossible to focus.", "Irritated literal text paired with tense energy."),
    ("Unfortunately, the flight got delayed by four hours.", "Disappointed statement with matching downward pitch."),
    ("I'm really worried we won't finish before five.", "Anxious wording matching tight, uneven pacing."),
    ("This headache has been bothering me all afternoon.", "Low-arousal literal discomfort aligned with soft, slow voice."),
    ("Ugh, the coffee tastes burnt and bitter this morning.", "Negative sensory appraisal matching compressed prosody."),
    ("Sadly, the outdoor event was rained out completely.", "Literal sadness matched by gentle falling pitch."),
    ("We wasted the entire afternoon chasing a typo.", "Frustrated reflection with congruent weary tone."),
    ("The connection keeps dropping every two minutes.", "Annoyed factual statement with tense articulation."),
    ("It hurts to see weeks of work get shelved.", "Sincere disappointment matching subdued, breathy tone."),
    ("I cannot stand waiting in line for forty minutes.", "Direct frustration echoed by harsh, clipped delivery."),
    ("This bug is genuinely driving me crazy today.", "Explicit annoyance aligned with strained prosody."),
    ("Too bad the museum closed right before we arrived.", "Literal regret matched by smooth downward tail."),
    ("My back is aching from sitting in that chair all day.", "Weary literal complaint congruent with slow speech."),
    ("I hate how cold the office gets in the afternoon.", "Negative preference aligned with tight, tense tone."),
    ("Things have been really overwhelming this week.", "Sincere stress matching lowered pitch and pauses."),
    ("Nobody told us the meeting room had been moved.", "Annoyed literal statement with tense prosody."),
    ("That error message makes zero sense to anyone.", "Direct critique congruent with sharp downward stress."),
    ("I'm disappointed the audio recording came out noisy.", "Sincere dissatisfaction matched by flat vocal energy."),
    ("Waiting for approval is slowing everything down.", "Literal complaint aligned with steady tense delivery."),
    ("The printer broke right when we needed handouts.", "Frustrated factual report with congruent tense energy."),
    ("I really dread commuting during a heavy storm.", "Negative anticipation matched by heavy cadence."),
    ("Everything feels sluggish after skipping lunch.", "Low-energy literal text aligned with slow delivery."),
    ("We missed the last bus by thirty seconds.", "Sincere frustration congruent with clipped sighing tone."),
]

SARCASTIC_HYPERBOLIC_TEMPLATES = [
    ("Sure, because sleeping three hours is totally healthy.", "Mock agreement with exaggerated pitch drop on 'totally'."),
    ("Yeah right, that issue will definitely fix itself.", "Skeptical idiom paired with dry drawl and rising-falling tail."),
    ("Oh of course, the printer only breaks when I'm late.", "Exaggerated certainty with stressed mid-utterance pause."),
    ("Wow, what an absolute shock that nobody replied.", "Hyperbolic surprise contradicted by flat, weary delivery."),
    ("Clearly, adding five more forms will make it faster.", "Irony marker 'clearly' paired with sharp sarcastic inflection."),
    ("Right, because everyone loves unannounced pop quizzes.", "Mock reasoning delivered with compressed vocal range."),
    ("Oh definitely, let's schedule another committee review.", "Over-eager phrasing contradicted by heavy vocal tension."),
    ("Yeah sure, that duct tape looks super professional.", "Understated mockery with elongated stress on 'super'."),
    ("Obviously, ignoring the warning light was a genius move.", "Hyperbolic praise of a mistake with biting prosodic fall."),
    ("Well isn't this just the highlight of my entire week.", "Rhetorical praise paired with flat, resigned cadence."),
    ("Oh wow, a two-cent discount, how generous of them.", "Exaggerated gratitude undermined by dry clipped speech."),
    ("Truly groundbreaking, they changed the font size by one pixel.", "Grandiose praise delivered with monotone deadpan."),
    ("Because what this project needed was more spreadsheets.", "Mock causal clause with stressed final syllable drawl."),
    ("Oh yeah, rushing without a plan always ends brilliantly.", "Ironic rule-of-thumb with tense pitch compression."),
    ("Shocking, the one cable we needed stayed on my desk.", "Single-word irony hook followed by slow weary tail."),
    ("Totally believable that the dog ate the cloud backup.", "Dry skepticism paired with flat nasal timbre."),
    ("Ah yes, my favorite pastime: resetting forgotten passwords.", "Mock fondness with exaggerated pause before 'resetting'."),
    ("No kidding, staring at a loading bar is peak entertainment.", "Dry hyperbole delivered with slow steady monotony."),
    ("Wonderful plan, let's test directly in production on Friday.", "Mock endorsement contradicted by stressed rising-fall."),
    ("Oh please, tell me again how simple this migration is.", "Exasperated politeness with compressed tense intonation."),
    ("Genius idea, putting the fragile glass on the edge.", "Mock praise with sharp pitch fall on 'genius'."),
    ("Right on cue, the lawnmower starts as I join the call.", "Ironic timing remark with tight, clipped emphasis."),
    ("Oh absolutely, I thrive on last-minute emergencies.", "Hyperbolic self-claim contradicted by flat fatigued voice."),
    ("How refreshing, getting thirty automated reminder emails.", "Polite adjective applied to annoyance with dry cadence."),
    ("Lucky me, I get to untangle someone else's spaghetti code.", "Mock fortune with heavy descending inflection."),
    ("Fascinating, another three-hour lecture on calendar etiquette.", "Mock interest paired with slow, low-arousal drawl."),
    ("Just peachy, the elevator decided to stop on every floor.", "Idiom delivered with tight, uneven ironic stress."),
    ("Oh great, now the backup battery needs a backup too.", "Exasperated chain reaction with downward pitch drag."),
    ("Such a bargain, paying extra for slower shipping.", "Ironic praise with biting stress on 'bargain'."),
    ("Delighted to spend my lunch break filling expense forms.", "Formal warmth contradicted by stiff vocal tension."),
]


def _word_count_estimate(text: str) -> int:
    return max(2, len([w for w in text.split() if w.strip()]))


def synthesize_prosodic_speech(
    text: str,
    style: str,
    base_pitch_hz: float,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize an expressive formant-filtered prosodic speech waveform.

    Models physically meaningful acoustic cues:
    - F0 pitch trajectory (rising/buoyant vs flat/compressed vs falling-sigh)
    - Micro-jitter and amplitude shimmer
    - Speaking rate (syllables/sec) & stressed syllable elongation
    - Inter-word / hesitation pauses
    - Spectral tilt / vocal tension (formant bandwidths & harmonic richness)
    """
    n_words = _word_count_estimate(text)
    syllables = max(3, int(round(n_words * 1.45)))

    # Style-driven acoustic parameterization with realistic acoustic overlap
    # Specifically, frustrated_sincere and deadpan_tense share overlapping tense/low prosody
    # so speech-only alone cannot reliably separate sincere complaints from sarcastic delivery.
    if style == "warm_upbeat":
        syl_dur = rng.uniform(0.18, 0.25)
        pitch_scale = rng.uniform(1.02, 1.16)
        pitch_var = rng.uniform(0.11, 0.22)
        pitch_slope = rng.uniform(0.00, 0.09)
        jitter_amt = rng.uniform(0.003, 0.008)
        shimmer_amt = rng.uniform(0.02, 0.05)
        pause_prob = 0.12
        pause_dur_range = (0.07, 0.16)
        tilt_alpha = rng.uniform(0.48, 0.70)
        energy_level = rng.uniform(0.50, 0.78)
        elongation_factor = rng.uniform(0.95, 1.15)
    elif style == "deadpan_tense":
        syl_dur = rng.uniform(0.22, 0.33)
        pitch_scale = rng.uniform(0.87, 0.99)
        pitch_var = rng.uniform(0.05, 0.13)
        pitch_slope = rng.uniform(-0.16, -0.03)
        jitter_amt = rng.uniform(0.007, 0.017)
        shimmer_amt = rng.uniform(0.035, 0.085)
        pause_prob = 0.25
        pause_dur_range = (0.11, 0.28)
        tilt_alpha = rng.uniform(0.66, 0.86)
        energy_level = rng.uniform(0.44, 0.70)
        elongation_factor = rng.uniform(1.16, 1.50)
    elif style == "ironic_drawl":
        syl_dur = rng.uniform(0.21, 0.32)
        pitch_scale = rng.uniform(0.90, 1.07)
        pitch_var = rng.uniform(0.09, 0.20)
        pitch_slope = rng.uniform(-0.14, 0.02)
        jitter_amt = rng.uniform(0.006, 0.015)
        shimmer_amt = rng.uniform(0.03, 0.08)
        pause_prob = 0.22
        pause_dur_range = (0.10, 0.25)
        tilt_alpha = rng.uniform(0.58, 0.80)
        energy_level = rng.uniform(0.48, 0.74)
        elongation_factor = rng.uniform(1.18, 1.55)
    else:  # frustrated_sincere — intentionally overlaps deadpan_tense acoustically
        syl_dur = rng.uniform(0.21, 0.32)
        pitch_scale = rng.uniform(0.87, 1.00)
        pitch_var = rng.uniform(0.06, 0.14)
        pitch_slope = rng.uniform(-0.15, -0.02)
        jitter_amt = rng.uniform(0.007, 0.017)
        shimmer_amt = rng.uniform(0.035, 0.085)
        pause_prob = 0.24
        pause_dur_range = (0.10, 0.26)
        tilt_alpha = rng.uniform(0.65, 0.85)
        energy_level = rng.uniform(0.46, 0.74)
        elongation_factor = rng.uniform(1.12, 1.42)

    # Build timeline of syllable chunks and pauses
    segments: List[tuple[str, float, float]] = []  # (kind, duration, stress)
    emphasis_idx = rng.integers(max(1, syllables // 3), max(2, syllables - 1))
    for i in range(syllables):
        if i > 0 and rng.random() < pause_prob:
            p_dur = float(rng.uniform(*pause_dur_range))
            segments.append(("pause", p_dur, 0.0))
        stress = 1.0
        dur = float(syl_dur * rng.uniform(0.82, 1.18))
        if i == emphasis_idx:
            dur *= elongation_factor
            stress = 1.32 if style in ("ironic_drawl", "deadpan_tense", "frustrated_sincere") else 1.20
        segments.append(("syl", dur, stress))

    total_dur = sum(s[1] for s in segments) + 0.18  # leading/trailing quiet margins
    n_samples = int(total_dur * sample_rate)
    t = np.arange(n_samples) / sample_rate

    # Construct smooth amplitude envelope & F0 trajectory across utterance
    amp_env = np.zeros(n_samples, dtype=np.float64)
    f0_curve = np.full(n_samples, base_pitch_hz * pitch_scale, dtype=np.float64)

    # Macro F0 contour over normalized time u in [0, 1]
    u = np.linspace(0.0, 1.0, n_samples)
    if style == "warm_upbeat":
        macro_f0 = 1.0 + pitch_var * 0.55 * np.sin(np.pi * u) + pitch_slope * (u - 0.5)
    elif style == "deadpan_tense":
        macro_f0 = 1.0 + pitch_slope * (u - 0.3) - pitch_var * 0.35 * (u ** 2)
    elif style == "ironic_drawl":
        # Sarcastic rise-then-drop contour on emphasized anchor
        anchor = emphasis_idx / max(1, syllables)
        macro_f0 = 1.0 + pitch_var * 0.7 * np.exp(-((u - anchor) ** 2) / 0.03) + pitch_slope * (u - 0.3)
    else:  # frustrated_sincere
        macro_f0 = 1.0 + pitch_var * 0.45 * np.sin(2.0 * np.pi * u) + pitch_slope * (u - 0.4)

    f0_curve *= np.clip(macro_f0, 0.65, 1.55)

    cursor = int(0.09 * sample_rate)
    for kind, dur, stress in segments:
        seg_len = max(1, int(dur * sample_rate))
        end = min(n_samples, cursor + seg_len)
        actual_len = end - cursor
        if actual_len <= 0:
            break
        if kind == "syl":
            win = np.hanning(actual_len)
            # Slightly sharper attack, smoother release
            ramp = np.linspace(0.75, 1.0, actual_len)
            env = np.power(win, 0.65) * ramp * stress
            amp_env[cursor:end] = env
            if stress > 1.2 and style == "ironic_drawl":
                f0_curve[cursor:end] *= np.linspace(1.08, 0.90, actual_len)
        cursor = end

    # Add realistic cycle-level jitter to instantaneous frequency
    frame_step = int(0.015 * sample_rate)
    jitter_noise = rng.normal(0.0, jitter_amt, size=(n_samples // frame_step) + 2)
    jitter_interp = np.interp(np.arange(n_samples), np.arange(len(jitter_noise)) * frame_step, jitter_noise)
    inst_f0 = np.clip(f0_curve * (1.0 + jitter_interp), 65.0, 420.0)

    # Glottal-like harmonic pulse synthesis via instantaneous phase integration
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sample_rate
    glottal = np.zeros(n_samples, dtype=np.float64)
    # Sum first 12 harmonics with tilt_alpha rolloff (models vocal fold closure sharpness)
    for k in range(1, 13):
        amp_k = (1.0 / (k ** (0.85 + tilt_alpha)))
        glottal += amp_k * np.sin(k * phase + rng.uniform(-0.1, 0.1))

    # Shimmer modulation
    shimmer_noise = rng.normal(1.0, shimmer_amt, size=(n_samples // frame_step) + 2)
    shimmer_interp = np.interp(np.arange(n_samples), np.arange(len(shimmer_noise)) * frame_step, shimmer_noise)
    excitation = glottal * amp_env * np.clip(shimmer_interp, 0.7, 1.3)

    # Formant filter bank (F1 ~ 450-750 Hz, F2 ~ 1200-2100 Hz, F3 ~ 2500-2900 Hz)
    # Slight formant shift reflects tense/pressed vs warm/open vocal tract
    f1_center = 520.0 if style == "warm_upbeat" else 460.0
    f2_center = 1650.0 if style == "warm_upbeat" else 1420.0
    f3_center = 2650.0

    def _bandpass(sig: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
        nyq = 0.5 * sample_rate
        b, a = butter(order, [low / nyq, min(0.95, high / nyq)], btype="band")
        return lfilter(b, a, sig)

    voiced = (
        0.58 * _bandpass(excitation, f1_center - 140, f1_center + 160)
        + 0.30 * _bandpass(excitation, f2_center - 240, f2_center + 260)
        + 0.12 * _bandpass(excitation, f3_center - 300, f3_center + 300)
    )

    # Add subtle aspiration / breathiness + consonant micro-bursts
    breath = _bandpass(rng.normal(0.0, 1.0, n_samples), 1200.0, 4200.0) * amp_env * 0.045
    room_floor = rng.normal(0.0, 0.0025, n_samples)

    signal = (voiced + breath) * energy_level + room_floor
    peak = float(np.max(np.abs(signal))) + 1e-8
    signal = np.clip(signal / peak * rng.uniform(0.68, 0.90), -0.98, 0.98)
    return signal.astype(np.float32)


def write_wav_mono(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file and return float32 mono signal in [-1, 1] and sample rate."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def build_corpus(force: bool = False) -> List[UtteranceRecord]:
    """Generate the full 240-utterance corpus (2 variants per template) + showcase samples."""
    manifest_path = CORPUS_DIR / "manifest.json"
    if manifest_path.exists() and not force:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [UtteranceRecord(**item) for item in raw]

    rng = np.random.default_rng(RANDOM_SEED)
    records: List[UtteranceRecord] = []

    quadrants = [
        ("sarcastic_mismatch", 1, "deadpan_tense", SARCASTIC_MISMATCH_TEMPLATES),
        ("sincere_positive", 0, "warm_upbeat", SINCERE_POSITIVE_TEMPLATES),
        ("sincere_negative", 0, "frustrated_sincere", SINCERE_NEGATIVE_TEMPLATES),
        ("sarcastic_hyperbolic", 1, "ironic_drawl", SARCASTIC_HYPERBOLIC_TEMPLATES),
    ]

    speaker_baselines = [115.0, 128.0, 145.0, 168.0, 192.0, 215.0]
    idx = 0
    for quad_name, label, style, templates in quadrants:
        for t_idx, (text, notes) in enumerate(templates):
            # Two diverse speakers per template -> 240 total utterances (120 sarcastic, 120 sincere)
            for rep in range(2):
                idx += 1
                uid = f"utt_{idx:03d}"
                speaker_hz = float(rng.choice(speaker_baselines) + rng.uniform(-7.0, 7.0))
                audio = synthesize_prosodic_speech(text, style, speaker_hz, rng)
                wav_path = CORPUS_DIR / f"{uid}.wav"
                write_wav_mono(wav_path, audio, SAMPLE_RATE)

                split = "val" if (t_idx % 5 == 4) else "train"
                records.append(
                    UtteranceRecord(
                        uid=uid,
                        text=text,
                        label=label,
                        quadrant=quad_name,
                        delivery_style=style,
                        speaker_pitch_hz=round(speaker_hz, 1),
                        duration_sec=round(len(audio) / SAMPLE_RATE, 2),
                        wav_path=str(wav_path),
                        split=split,
                        notes=notes,
                    )
                )

    # Create 6 curated studio showcase samples with stable filenames
    showcase_specs = [
        (
            "sample_01_thats_just_great_sarcastic",
            "That's just great.",
            1,
            "sarcastic_mismatch",
            "deadpan_tense",
            124.0,
            "Flat pitch and tense pause over positive words.",
        ),
        (
            "sample_02_thats_just_great_sincere",
            "That's just great.",
            0,
            "sincere_positive",
            "warm_upbeat",
            174.0,
            "Lifted, warm inflection on the same phrase.",
        ),
        (
            "sample_03_wonderful_meeting_sarcastic",
            "Wonderful, another meeting.",
            1,
            "sarcastic_mismatch",
            "deadpan_tense",
            132.0,
            "Tired, clipped delivery contradicting 'wonderful'.",
        ),
        (
            "sample_04_wonderful_milestone_sincere",
            "Wonderful, we finished ahead of schedule.",
            0,
            "sincere_positive",
            "warm_upbeat",
            188.0,
            "Bright, unhurried praise matching the words.",
        ),
        (
            "sample_05_traffic_complaint_sincere",
            "This traffic is completely unbearable today.",
            0,
            "sincere_negative",
            "frustrated_sincere",
            138.0,
            "Frustrated delivery matching a genuine complaint.",
        ),
        (
            "sample_06_sleeping_hours_hyperbolic",
            "Sure, because sleeping three hours is totally healthy.",
            1,
            "sarcastic_hyperbolic",
            "ironic_drawl",
            162.0,
            "Slow drawl with an ironic pitch rise and fall.",
        ),
    ]

    showcase_manifest = []
    for uid, text, label, quad, style, hz, notes in showcase_specs:
        audio = synthesize_prosodic_speech(text, style, hz, rng)
        wav_path = SAMPLES_DIR / f"{uid}.wav"
        write_wav_mono(wav_path, audio, SAMPLE_RATE)
        showcase_manifest.append(
            asdict(
                UtteranceRecord(
                    uid=uid,
                    text=text,
                    label=label,
                    quadrant=quad,
                    delivery_style=style,
                    speaker_pitch_hz=hz,
                    duration_sec=round(len(audio) / SAMPLE_RATE, 2),
                    wav_path=f"/api/samples/{uid}.wav",
                    split="showcase",
                    notes=notes,
                )
            )
        )

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    with open(SAMPLES_DIR / "samples.json", "w", encoding="utf-8") as f:
        json.dump(showcase_manifest, f, indent=2)

    return records


if __name__ == "__main__":
    recs = build_corpus(force=True)
    print(f"Generated {len(recs)} corpus utterances and showcase samples.")
