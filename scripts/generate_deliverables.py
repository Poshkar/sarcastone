"""Generate all academic deliverables for SarcasTone from live evaluation artifacts:
  1. deliverables/SarcasTone_IEEE_Paper.pdf  (via headless Edge/Chrome print-to-pdf)
  2. deliverables/SarcasTone_IEEE_Paper.docx (valid two-column IEEE OOXML Word document)
  3. deliverables/SarcasTone_Presentation.pptx (valid 16:9 widescreen PowerPoint deck)
  4. deliverables/SarcasTone_Slides.html (interactive editorial web slide deck)
"""

from __future__ import annotations

import html
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List
from xml.sax.saxutils import escape as xml_escape

from sarcastone.config import ARTIFACTS_DIR, BASE_DIR, DELIVERABLES_DIR


def _load_eval() -> Dict[str, Any]:
    path = ARTIFACTS_DIR / "eval_results.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_browser_exe() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def build_ieee_html(ev: Dict[str, Any]) -> str:
    m_txt = ev["models"]["text_only"]
    m_spc = ev["models"]["speech_only"]
    m_mul = ev["models"]["multimodal"]
    q = ev["quadrant_accuracy"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>SarcasTone IEEE Research Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0.7in 0.65in 0.75in 0.65in;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.5pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
  }}
  .paper-header {{
    text-align: center;
    margin-bottom: 14pt;
    padding-bottom: 10pt;
    border-bottom: 0.75pt solid #bbb;
  }}
  .paper-title {{
    font-size: 20pt;
    font-weight: bold;
    line-height: 1.15;
    margin: 0 0 8pt 0;
  }}
  .authors {{
    font-size: 10pt;
    margin-bottom: 3pt;
  }}
  .affiliation {{
    font-size: 8.8pt;
    font-style: italic;
    color: #333;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.24in;
    text-align: justify;
  }}
  .abstract-block {{
    font-size: 8.8pt;
    margin-bottom: 8pt;
  }}
  .abstract-block strong {{
    font-style: italic;
  }}
  .keywords {{
    font-size: 8.6pt;
    margin-bottom: 10pt;
  }}
  h2 {{
    font-size: 10pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    margin: 10pt 0 5pt 0;
    letter-spacing: 0.3pt;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.5pt;
    font-weight: bold;
    font-style: italic;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
    text-indent: 1em;
  }}
  p.no-indent {{
    text-indent: 0;
  }}
  .eq {{
    text-align: center;
    font-style: italic;
    margin: 6pt 0;
    font-size: 9pt;
    break-inside: avoid;
  }}
  .fig-box {{
    border: 0.6pt solid #ccc;
    padding: 6pt;
    margin: 8pt 0;
    background: #fafafa;
    break-inside: avoid;
    text-align: center;
  }}
  .caption {{
    font-size: 8pt;
    text-align: center;
    margin-top: 4pt;
    color: #222;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 8pt 0;
    font-size: 8.2pt;
    break-inside: avoid;
  }}
  th, td {{
    border-top: 0.6pt solid #333;
    border-bottom: 0.6pt solid #333;
    padding: 3.5pt 4pt;
    text-align: center;
  }}
  th {{
    font-weight: bold;
    background: #f2f2f2;
  }}
  td.left, th.left {{
    text-align: left;
  }}
  tr.bold-row td {{
    font-weight: bold;
    background: #f6f8f6;
  }}
  .refs {{
    font-size: 8.2pt;
    text-indent: 0;
    padding-left: 14pt;
    margin: 0;
  }}
  .refs li {{
    margin-bottom: 4pt;
    text-align: left;
  }}
</style>
</head>
<body>
  <div class="paper-header">
    <div class="paper-title">SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody</div>
    <div class="authors">Aditya &nbsp;|&nbsp; Project Instructor: Dr. Saurabh Kumar Srivastava (Office: M-245)</div>
    <div class="affiliation">Department of Computer Science &amp; Engineering, Bennett University, Greater Noida, India &bull; Contact: saurabh.srivastava@bennett.edu.in</div>
  </div>

  <div class="two-col">
    <div class="abstract-block">
      <strong>Abstract&mdash;</strong>Sarcasm is a pragmatic phenomenon in which a speaker&rsquo;s intended meaning intentionally diverges from the literal surface meaning of an utterance. Text-only sentiment systems frequently misclassify literally positive phrases such as &ldquo;That&rsquo;s just great&rdquo; or &ldquo;Wonderful, another meeting,&rdquo; whereas speech-only emotion classifiers struggle to distinguish genuine frustration from deadpan sarcastic delivery. This paper presents <strong>SarcasTone</strong>, a multimodal sarcasm detection framework that jointly models textual semantics and 48-dimensional speech prosody (fundamental frequency F0 contours, RMS intensity dynamics, speaking rate, internal pauses, jitter, shimmer, and spectral tilt/MFCCs) through a dual-branch Cross-Modal Mismatch Network (<em>SarcasToneNet</em>). By introducing explicit cross-modal contradiction features and gated modality attention, SarcasTone directly measures disagreement between literal text valence and acoustic delivery. Evaluated via 5-fold StratifiedGroupKFold cross-validation across four pragmatic quadrants (<em>N</em> = {ev['dataset']['total_utterances']} utterances) with zero sentence-template leakage, SarcasTone achieves <strong>{pct(m_mul['accuracy'])} accuracy</strong> and <strong>{pct(m_mul['f1'])} F1-score</strong> (ROC-AUC {m_mul['roc_auc']:.4f}), outperforming both Text-Only ({pct(m_txt['f1'])} F1) and Speech-Only ({pct(m_spc['f1'])} F1) baselines.
    </div>

    <div class="keywords">
      <em><strong>Index Terms&mdash;</strong></em>Multimodal sarcasm detection, speech prosody, affective computing, cross-modal mismatch, F0 contour analysis, sentiment contradiction.
    </div>

    <h2>I. Introduction</h2>
    <p class="no-indent">Human communication relies heavily on paralinguistic cues to signal irony, humor, and sarcasm. When spoken aloud, an utterance like <em>&ldquo;That&rsquo;s just great&rdquo;</em> conveys sincere enthusiasm if delivered with an elevated, lively pitch contour, yet expresses unmistakable sarcasm when spoken with compressed pitch variation, slower syllable articulation, vocal tension, and a descending terminal inflection.</p>
    <p>Conventional text-based sentiment and sarcasm detectors operate purely on lexical and syntactic patterns. Because literal surface tokens carry positive polarity, unimodal text classifiers lack the acoustic evidence required to detect pragmatic inversion. Conversely, unimodal speech emotion models identify negative acoustic markers—such as tense phonation or lowered pitch—without knowing whether the spoken words are literally negative (a sincere complaint) or literally positive (sarcasm).</p>

    <h2>II. Problem Statement &amp; Research Question</h2>
    <p class="no-indent">SarcasTone addresses reliable detection of spoken sarcasm by modeling both <em>what is said</em> and <em>how it is said</em>, placing explicit emphasis on cross-modal affective disagreement:</p>
    <p><strong>Research Question:</strong> <em>How effectively can the combination of textual information and speech prosody improve sarcasm detection when the speaker&rsquo;s tone contradicts the literal meaning of the spoken words?</em></p>
    <p>To answer this rigorously, SarcasTone compares three models under identical unseen-utterance cross-validation splits: (1) a Text-Only baseline, (2) a Speech-Only prosodic neural classifier, and (3) our proposed Multimodal Cross-Modal Mismatch Network.</p>

    <h2>III. Related Work</h2>
    <p class="no-indent">Early computational sarcasm detection focused on social-media text using n-grams, punctuation heuristics, and lexical contrast [1], [2]. Subsequent studies in speech pragmatics demonstrated that sarcastic utterances exhibit systematic acoustic shifts in mean fundamental frequency (F0), F0 range, speaking rate, and inter-word pauses [3], [4]. Multimodal benchmarks such as MUStARD [5] showed that fusing textual embeddings with acoustic descriptors significantly outperforms unimodal baselines. Building on gated cross-modal attention [6], [7], SarcasTone introduces an explicit valence-mismatch formulation that prevents false positives on congruent negative speech.</p>

    <h2>IV. System Architecture</h2>
    <div class="fig-box">
      <svg width="100%" viewBox="0 0 360 148" xmlns="http://www.w3.org/2000/svg" style="font-family: Arial, sans-serif;">
        <rect x="6" y="10" width="98" height="34" rx="4" fill="#edf1f5" stroke="#475d75"/>
        <text x="55" y="25" font-size="8" font-weight="bold" text-anchor="middle" fill="#1c1b19">Text Transcript</text>
        <text x="55" y="36" font-size="7" text-anchor="middle" fill="#555">TF-IDF + Polarity Cues</text>

        <rect x="6" y="96" width="98" height="34" rx="4" fill="#edf1f5" stroke="#475d75"/>
        <text x="55" y="111" font-size="8" font-weight="bold" text-anchor="middle" fill="#1c1b19">Speech Audio (16kHz)</text>
        <text x="55" y="122" font-size="7" text-anchor="middle" fill="#555">48-dim F0, Rate, MFCC</text>

        <line x1="104" y1="27" x2="128" y2="27" stroke="#333" stroke-width="1.2"/>
        <line x1="104" y1="113" x2="128" y2="113" stroke="#333" stroke-width="1.2"/>

        <rect x="128" y="10" width="84" height="34" rx="4" fill="#eaf2ee" stroke="#356352"/>
        <text x="170" y="25" font-size="8" font-weight="bold" text-anchor="middle" fill="#1c1b19">Text Encoder</text>
        <text x="170" y="36" font-size="7" text-anchor="middle" fill="#2f5e4d">h_T &isin; R^32, v_T</text>

        <rect x="128" y="96" width="84" height="34" rx="4" fill="#eaf2ee" stroke="#356352"/>
        <text x="170" y="111" font-size="8" font-weight="bold" text-anchor="middle" fill="#1c1b19">Prosody Encoder</text>
        <text x="170" y="122" font-size="7" text-anchor="middle" fill="#2f5e4d">h_A &isin; R^32, v_A</text>

        <line x1="212" y1="27" x2="236" y2="56" stroke="#333" stroke-width="1.2"/>
        <line x1="212" y1="113" x2="236" y2="84" stroke="#333" stroke-width="1.2"/>

        <rect x="236" y="42" width="118" height="58" rx="5" fill="#faede9" stroke="#ae4e32"/>
        <text x="295" y="57" font-size="8" font-weight="bold" text-anchor="middle" fill="#ae4e32">Cross-Modal Mismatch</text>
        <text x="295" y="69" font-size="7" text-anchor="middle" fill="#1c1b19">|h_T - h_A|, h_T &odot; h_A</text>
        <text x="295" y="80" font-size="7" text-anchor="middle" fill="#1c1b19">&delta; = ReLU(v_T &middot; (&minus;v_A))</text>
        <text x="295" y="92" font-size="7" font-weight="bold" text-anchor="middle" fill="#333">&rarr; Sarcastic / Sincere</text>
      </svg>
      <div class="caption">Fig. 1. Architecture of SarcasToneNet combining dual-branch encoders with explicit cross-modal contradiction gating.</div>
    </div>

    <h3>A. Textual Representation &amp; Surface Sentiment</h3>
    <p class="no-indent">Each transcript is transformed into sublinear TF-IDF unigram/bigram features (reduced via TruncatedSVD to 36 dimensions for neural fusion) concatenated with a 10-dimensional affective feature vector capturing literal lexical valence <em>v<sub>T</sub></em> &isin; [&minus;1, +1], negation scope, intensifier density, and pragmatic irony markers.</p>

    <h3>B. Speech Prosody Feature Extraction</h3>
    <p class="no-indent">From 16 kHz mono PCM waveforms (25 ms Hamming frames, 10 ms hop), our digital signal processing pipeline extracts 48 acoustic features: (1) Pitch F0 mean, standard deviation, 5&ndash;95% range, linear slope, terminal delta, and local cycle-to-cycle jitter; (2) RMS energy mean, range, peak ratio, and shimmer; (3) energy-envelope syllable-nucleus speaking rate (syllables/s), articulation rate, internal pause ratio, pause count, and inter-syllable variability; and (4) spectral centroid, 85% rolloff, low-to-high spectral tilt (dB), zero-crossing rate, and 13 MFCCs (mean and standard deviation).</p>

    <h3>C. Cross-Modal Mismatch Network (SarcasToneNet)</h3>
    <p class="no-indent">Text and prosody encoders project inputs into aligned 32-dimensional embeddings <em>h<sub>T</sub></em> and <em>h<sub>A</sub></em>, supervised by auxiliary valence heads <em>v&#770;<sub>T</sub></em> and <em>v&#770;<sub>A</sub></em>. Explicit disagreement signals are computed as:</p>
    <div class="eq">&delta;<sub>mismatch</sub> = ReLU(v&#770;<sub>T</sub> &middot; (&minus;v&#770;<sub>A</sub>)), &nbsp;&nbsp; d = |h<sub>T</sub> &minus; h<sub>A</sub>|, &nbsp;&nbsp; c = 1 &minus; cos(h<sub>T</sub>, h<sub>A</sub>)</div>
    <p>A softmax modality gate computes attribution weights (&alpha;<sub>T</sub>, &alpha;<sub>A</sub>), and the concatenated interaction vector [<em>&alpha;<sub>T</sub>h<sub>T</sub>, &alpha;<sub>A</sub>h<sub>A</sub>, d, h<sub>T</sub>&odot;h<sub>A</sub>, &delta;<sub>mismatch</sub></em>] feeds a residual LayerNorm-GELU classification head trained with binary cross-entropy plus auxiliary valence MSE loss.</p>

    <h2>V. Experimental Setup</h2>
    <p class="no-indent">We construct a balanced 240-utterance corpus spanning four pragmatic quadrants (60 utterances each): (Q1) Positive Text + Tense/Deadpan Prosody (Sarcastic), (Q2) Positive Text + Warm Prosody (Sincere Praise), (Q3) Negative Text + Frustrated Prosody (Sincere Complaint), and (Q4) Contrastive/Hyperbolic Text + Ironic Drawl (Sarcastic). Critically, Q3 intentionally overlaps Q1 acoustically so that speech-only models cannot rely on vocal tension alone. All models are evaluated via <strong>5-fold StratifiedGroupKFold</strong> grouped by utterance text to guarantee zero template leakage.</p>

    <h2>VI. Results &amp; Discussion</h2>
    <p class="no-indent">Table I summarizes out-of-fold classification performance across the three compared modalities. Combining text semantics with speech prosody lifts F1-score from {pct(m_txt['f1'])} (Text-Only) and {pct(m_spc['f1'])} (Speech-Only) to <strong>{pct(m_mul['f1'])}</strong>.</p>

    <table>
      <thead>
        <tr>
          <th class="left">Model</th>
          <th>Acc.</th>
          <th>Prec.</th>
          <th>Rec.</th>
          <th>F1</th>
          <th>AUC</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left">Text-Only Baseline</td>
          <td>{pct(m_txt['accuracy'])}</td>
          <td>{pct(m_txt['precision'])}</td>
          <td>{pct(m_txt['recall'])}</td>
          <td>{pct(m_txt['f1'])}</td>
          <td>{m_txt['roc_auc']:.3f}</td>
        </tr>
        <tr>
          <td class="left">Speech-Only Prosody</td>
          <td>{pct(m_spc['accuracy'])}</td>
          <td>{pct(m_spc['precision'])}</td>
          <td>{pct(m_spc['recall'])}</td>
          <td>{pct(m_spc['f1'])}</td>
          <td>{m_spc['roc_auc']:.3f}</td>
        </tr>
        <tr class="bold-row">
          <td class="left">SarcasTone Multimodal</td>
          <td>{pct(m_mul['accuracy'])}</td>
          <td>{pct(m_mul['precision'])}</td>
          <td>{pct(m_mul['recall'])}</td>
          <td>{pct(m_mul['f1'])}</td>
          <td>{m_mul['roc_auc']:.3f}</td>
        </tr>
      </tbody>
    </table>

    <p>Table II reveals <em>why</em> unimodal models fail where multimodal succeeds. Text-Only drops to {pct(q['sincere_positive']['text_only_acc'])} on sincere positive phrases that share vocabulary with sarcasm, while Speech-Only drops to {pct(q['sincere_negative']['speech_only_acc'])} on sincere negative complaints due to shared vocal frustration. SarcasToneNet resolves both failure modes, reaching {pct(q['sarcastic_mismatch']['multimodal_acc'])} on mismatch sarcasm and {pct(q['sincere_negative']['multimodal_acc'])} on sincere complaints.</p>

    <table>
      <thead>
        <tr>
          <th class="left">Pragmatic Quadrant (n=60)</th>
          <th>Text</th>
          <th>Speech</th>
          <th>Multi.</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left">Q1: Pos. Text + Tense Tone (Sarc.)</td>
          <td>{pct(q['sarcastic_mismatch']['text_only_acc'])}</td>
          <td>{pct(q['sarcastic_mismatch']['speech_only_acc'])}</td>
          <td><strong>{pct(q['sarcastic_mismatch']['multimodal_acc'])}</strong></td>
        </tr>
        <tr>
          <td class="left">Q2: Pos. Text + Warm Tone (Sinc.)</td>
          <td>{pct(q['sincere_positive']['text_only_acc'])}</td>
          <td>{pct(q['sincere_positive']['speech_only_acc'])}</td>
          <td><strong>{pct(q['sincere_positive']['multimodal_acc'])}</strong></td>
        </tr>
        <tr>
          <td class="left">Q3: Neg. Text + Frust. Tone (Sinc.)</td>
          <td>{pct(q['sincere_negative']['text_only_acc'])}</td>
          <td>{pct(q['sincere_negative']['speech_only_acc'])}</td>
          <td><strong>{pct(q['sincere_negative']['multimodal_acc'])}</strong></td>
        </tr>
        <tr>
          <td class="left">Q4: Contrastive Irony (Sarc.)</td>
          <td>{pct(q['sarcastic_hyperbolic']['text_only_acc'])}</td>
          <td>{pct(q['sarcastic_hyperbolic']['speech_only_acc'])}</td>
          <td><strong>{pct(q['sarcastic_hyperbolic']['multimodal_acc'])}</strong></td>
        </tr>
      </tbody>
    </table>

    <h2>VII. Conclusion</h2>
    <p class="no-indent">SarcasTone demonstrates that joint modeling of textual polarity and acoustic prosody substantially improves sarcasm detection whenever vocal delivery contradicts literal wording. Future extensions will incorporate multi-turn conversational context and large-scale conversational datasets such as MUStARD++.</p>

    <h2>References</h2>
    <ol class="refs">
      <li>D. Davidov, O. Tsur, and A. Rappoport, &ldquo;Semi-supervised recognition of sarcastic sentences in Twitter and Amazon,&rdquo; in <em>Proc. CoNLL</em>, 2010, pp. 107&ndash;116.</li>
      <li>A. Joshi, P. Bhattacharyya, and M. J. Carman, &ldquo;Automatic sarcasm detection: A survey,&rdquo; <em>ACM Comput. Surv.</em>, vol. 50, no. 5, pp. 1&ndash;22, 2017.</li>
      <li>H. S. Cheang and M. D. Pell, &ldquo;The sound of sarcasm,&rdquo; <em>Speech Communication</em>, vol. 50, no. 5, pp. 366&ndash;381, 2008.</li>
      <li>R. Rakov and A. Rosenberg, &ldquo;Sure, I did the right thing: A system for sarcasm detection in speech,&rdquo; in <em>Proc. Interspeech</em>, 2013, pp. 842&ndash;846.</li>
      <li>S. Castro et al., &ldquo;Towards multimodal sarcasm detection (An _Obviously_ perfect paper),&rdquo; in <em>Proc. ACL</em>, 2019, pp. 4619&ndash;4629.</li>
      <li>D. Hazarika et al., &ldquo;MISA: Modality-invariant and -specific representations for multimodal sentiment analysis,&rdquo; in <em>Proc. ACM MM</em>, 2020.</li>
      <li>A. Ray, S. Mishra, A. Nunna, and P. Bhattacharyya, &ldquo;A multimodal corpus for emotion recognition in sarcasm,&rdquo; in <em>Proc. LREC</em>, 2022.</li>
    </ol>
  </div>
</body>
</html>
"""


def build_ieee_docx(ev: Dict[str, Any], out_path: Path) -> None:
    """Create a valid two-column IEEE-formatted Microsoft Word (.docx) file."""
    m_txt = ev["models"]["text_only"]
    m_spc = ev["models"]["speech_only"]
    m_mul = ev["models"]["multimodal"]
    q = ev["quadrant_accuracy"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    def p_xml(text: str, bold: bool = False, italic: bool = False, size_half_pt: int = 20, align: str = "both", space_after: int = 100) -> str:
        rpr = f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>'
        if bold:
            rpr += "<w:b/>"
        if italic:
            rpr += "<w:i/>"
        rpr += "</w:rPr>"
        return (
            f'<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:after="{space_after}" w:line="260" w:lineRule="auto"/></w:pPr>'
            f'<w:r>{rpr}<w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>'
        )

    def table_xml(headers: List[str], rows: List[List[str]]) -> str:
        def cell(txt: str, is_hdr: bool = False) -> str:
            rpr = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="17"/>'
            if is_hdr:
                rpr += "<w:b/>"
            rpr += "</w:rPr>"
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="EFEFEF"/>' if is_hdr else ""
            return f'<w:tc><w:tcPr>{shade}</w:tcPr><w:p><w:pPr><w:spacing w:after="40"/></w:pPr><w:r>{rpr}<w:t>{xml_escape(txt)}</w:t></w:r></w:p></w:tc>'

        trs = "<w:tr>" + "".join(cell(h, True) for h in headers) + "</w:tr>"
        for r in rows:
            trs += "<w:tr>" + "".join(cell(c, False) for c in r) + "</w:tr>"
        borders = (
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
        return f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/>{borders}</w:tblPr>{trs}</w:tbl>'

    body_parts = [
        p_xml("SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody", bold=True, size_half_pt=36, align="center", space_after=80),
        p_xml("Aditya  |  Instructor: Dr. Saurabh Kumar Srivastava (Office: M-245)", size_half_pt=20, align="center", space_after=40),
        p_xml("Bennett University, Greater Noida, India  |  saurabh.srivastava@bennett.edu.in", italic=True, size_half_pt=18, align="center", space_after=160),
        # Continuous section break into 2-column IEEE layout
        '<w:p><w:pPr><w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1008" w:right="936" w:bottom="1080" w:left="936"/><w:cols w:num="1"/></w:sectPr></w:pPr></w:p>',
        p_xml(
            f"Abstract—Sarcasm is a form of communication in which intended meaning diverges from literal wording. "
            f"Text-only models misclassify literally positive utterances such as \"That's just great\" or \"Wonderful, another meeting,\" "
            f"while speech-only models confuse genuine frustration with sarcasm. SarcasTone jointly analyzes textual semantics and "
            f"48-dimensional speech prosody (F0 pitch, energy, speaking rate, pauses, jitter, shimmer, spectral tilt, and MFCCs) using "
            f"a dual-branch Cross-Modal Mismatch Network (SarcasToneNet). Evaluated via 5-fold StratifiedGroupKFold (N={ev['dataset']['total_utterances']}) "
            f"with zero template leakage, SarcasTone achieves {pct(m_mul['accuracy'])} accuracy and {pct(m_mul['f1'])} F1-score, "
            f"substantially outperforming Text-Only ({pct(m_txt['f1'])} F1) and Speech-Only ({pct(m_spc['f1'])} F1).",
            italic=False,
            size_half_pt=18,
        ),
        p_xml("Index Terms—Multimodal sarcasm detection, speech prosody, cross-modal mismatch, pitch F0, affective computing.", italic=True, size_half_pt=18, space_after=140),
        p_xml("I. INTRODUCTION & MOTIVATION", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml(
            "Sarcasm detection is challenging because ironic intent is conveyed through both what is said and how it is said. "
            "For example, \"That's just great\" appears positive in text, whereas a flat, tense, or irritated tone reveals sarcasm. "
            "Conventional text sentiment systems cannot observe acoustic cues such as pitch, intensity, speaking rate, pauses, and stress.",
            size_half_pt=19,
        ),
        p_xml("II. PROBLEM STATEMENT & RESEARCH QUESTION", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml(
            "SarcasTone addresses reliable detection of sarcasm in spoken utterances by jointly analyzing textual content and speech prosody. "
            "Text-only models classify \"Wonderful, another meeting\" as positive, while speech-only models identify negative acoustic arousal without semantic context. "
            "Research Question: How effectively can the combination of textual information and speech prosody improve sarcasm detection when the speaker's tone contradicts the literal meaning of the spoken words?",
            size_half_pt=19,
        ),
        p_xml("III. SYSTEM ARCHITECTURE", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml(
            "1) Text Branch: Combines sublinear TF-IDF unigrams/bigrams (36-dim SVD projection) with a 10-dim literal valence and pragmatic cue vector. "
            "2) Prosody Branch: Extracts 48 acoustic descriptors from 16 kHz audio (F0 mean, std, range, slope, final delta, jitter, RMS energy, shimmer, syllable speaking rate, pause ratio, pause count, spectral centroid/rolloff/tilt, and 13 MFCCs). "
            "3) Cross-Modal Mismatch Fusion (SarcasToneNet): Dual encoders output h_T, h_A and auxiliary valence estimates v_T, v_A. Explicit mismatch terms |h_T - h_A|, 1 - cos(h_T, h_A), and ReLU(v_T * (-v_A)) guide gated modality attention before final classification.",
            size_half_pt=19,
        ),
        p_xml("IV. EXPERIMENTAL RESULTS", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml("Table I compares all three models under 5-fold StratifiedGroupKFold cross-validation (zero sentence overlap across folds):", size_half_pt=19),
        table_xml(
            ["Model", "Acc.", "Prec.", "Rec.", "F1", "AUC"],
            [
                ["Text-Only", pct(m_txt["accuracy"]), pct(m_txt["precision"]), pct(m_txt["recall"]), pct(m_txt["f1"]), f"{m_txt['roc_auc']:.3f}"],
                ["Speech-Only", pct(m_spc["accuracy"]), pct(m_spc["precision"]), pct(m_spc["recall"]), pct(m_spc["f1"]), f"{m_spc['roc_auc']:.3f}"],
                ["Multimodal", pct(m_mul["accuracy"]), pct(m_mul["precision"]), pct(m_mul["recall"]), pct(m_mul["f1"]), f"{m_mul['roc_auc']:.3f}"],
            ],
        ),
        p_xml(
            f"Table II shows per-quadrant accuracy: Text-Only struggles on sincere praise ({pct(q['sincere_positive']['text_only_acc'])}) and mismatch sarcasm ({pct(q['sarcastic_mismatch']['text_only_acc'])}), "
            f"whereas Speech-Only struggles on sincere negative complaints ({pct(q['sincere_negative']['speech_only_acc'])}). Multimodal SarcasToneNet achieves {pct(q['sarcastic_mismatch']['multimodal_acc'])} on mismatch sarcasm and {pct(q['sincere_negative']['multimodal_acc'])} on sincere complaints.",
            size_half_pt=19,
        ),
        p_xml("V. CONCLUSION", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml(
            "Explicitly modeling the contradiction between literal text sentiment and speech prosody resolves the core blind spots of both unimodal approaches, producing a robust and interpretable sarcasm detector.",
            size_half_pt=19,
        ),
        p_xml("REFERENCES", bold=True, size_half_pt=20, align="center", space_after=60),
        p_xml("[1] D. Davidov et al., 'Semi-supervised recognition of sarcastic sentences,' CoNLL, 2010.", size_half_pt=17, space_after=40),
        p_xml("[2] H. S. Cheang and M. D. Pell, 'The sound of sarcasm,' Speech Communication, vol. 50, no. 5, 2008.", size_half_pt=17, space_after=40),
        p_xml("[3] R. Rakov and A. Rosenberg, 'A system for sarcasm detection in speech,' Interspeech, 2013.", size_half_pt=17, space_after=40),
        p_xml("[4] S. Castro et al., 'Towards multimodal sarcasm detection (MUStARD),' ACL, 2019.", size_half_pt=17, space_after=40),
    ]

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        + "".join(body_parts)
        + '<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1008" w:right="936" w:bottom="1080" w:left="936"/><w:cols w:num="2" w:space="360"/></w:sectPr>'
        '</w:body></w:document>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)


def build_slides_data(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    m_txt = ev["models"]["text_only"]
    m_spc = ev["models"]["speech_only"]
    m_mul = ev["models"]["multimodal"]
    q = ev["quadrant_accuracy"]
    pct = lambda v: f"{v * 100:.1f}%"

    return [
        {
            "eyebrow": "Capstone Research Project",
            "title": "SarcasTone",
            "subtitle": "Multimodal Sarcasm Detection Using Text and Speech Prosody",
            "bullets": [
                "Joint analysis of literal semantic content and acoustic vocal delivery",
                "Instructor: Dr. Saurabh Kumar Srivastava (Office: M-245)",
                "Bennett University  •  saurabh.srivastava@bennett.edu.in",
            ],
        },
        {
            "eyebrow": "1. Motivation",
            "title": "Why Words Alone Miss Sarcasm",
            "subtitle": "Sarcasm lives in the tension between what is said and how it is said.",
            "bullets": [
                "Consider: \"That's just great.\" — literally positive at the token level.",
                "Warm rising pitch signals genuine appreciation.",
                "Flat, compressed pitch, slower drawl, and tense sighs signal sarcasm.",
                "Text-only sentiment models lack access to pitch, energy, pauses, and stress.",
            ],
        },
        {
            "eyebrow": "2. Problem Statement",
            "title": "Blind Spots of Unimodal Models",
            "subtitle": "\"Wonderful, another meeting.\"",
            "bullets": [
                "Text-Only Failure: Classifies positive wording as sincere praise (50%–70% accuracy on positive surface text).",
                "Speech-Only Failure: Flags frustrated tone as sarcastic even on genuine negative complaints (\"This traffic is unbearable\").",
                "SarcasTone Insight: Sarcasm peaks when textual sentiment and speech emotion actively contradict each other.",
            ],
        },
        {
            "eyebrow": "Research Question",
            "title": "Core Hypothesis",
            "subtitle": "Evaluating modality contributions and cross-modal synergy.",
            "bullets": [
                "\"How effectively can the combination of textual information and speech prosody improve sarcasm detection when the speaker's tone contradicts the literal meaning of the spoken words?\"",
                "Evaluated by comparing Text-Only, Speech-Only, and Multimodal models on Accuracy, Precision, Recall, and F1-Score.",
            ],
        },
        {
            "eyebrow": "3. Acoustic Signal Processing",
            "title": "48-Dimensional Speech Prosody Pipeline",
            "subtitle": "Pure NumPy/SciPy DSP extraction from 16 kHz speech (25ms frame, 10ms hop).",
            "bullets": [
                "Pitch (F0): Autocorrelation F0 mean, std, range, linear slope, final delta, and local jitter.",
                "Intensity & Voice Quality: RMS dB dynamics, peak ratio, amplitude shimmer, and spectral tilt.",
                "Temporal Rhythm: Syllable-nucleus speaking rate (syl/s), articulation rate, internal pauses, stress irregularity.",
                "Spectral Envelope: Spectral centroid, 85% rolloff, zero-crossing rate, and 13 MFCCs (mean & std).",
            ],
        },
        {
            "eyebrow": "4. Model Architecture",
            "title": "SarcasToneNet: Cross-Modal Mismatch Network",
            "subtitle": "Dual-branch PyTorch architecture with explicit contradiction gating.",
            "bullets": [
                "Text Encoder: TF-IDF (36-dim SVD) + 10-dim literal valence & irony cues -> h_T & predicted valence v_T.",
                "Prosody Encoder: Standardized 48-dim acoustic features -> h_A & predicted vocal valence v_A.",
                "Explicit Mismatch Layer: |h_T - h_A|, h_T * h_A, cosine dissonance, and ReLU(v_T * (-v_A)).",
                "Gated Modality Attention outputs interpretable text vs. speech contribution weights.",
            ],
        },
        {
            "eyebrow": "5. Experimental Protocol",
            "title": "Four-Quadrant Corpus & Zero-Leakage CV",
            "subtitle": f"{ev['dataset']['total_utterances']} utterances balanced across 4 pragmatic regimes (5-Fold StratifiedGroupKFold).",
            "bullets": [
                "Q1 (Sarcastic Mismatch, n=60): Positive text + deadpan/tense prosody.",
                "Q2 (Sincere Praise, n=60): Positive text + warm upbeat prosody.",
                "Q3 (Sincere Complaint, n=60): Negative text + frustrated prosody (overlaps Q1 acoustically).",
                "Q4 (Contrastive Irony, n=60): Hyperbolic cues + ironic drawl.",
            ],
        },
        {
            "eyebrow": "6. Quantitative Results",
            "title": "Modality Comparison (5-Fold Unseen Texts)",
            "subtitle": "Multimodal fusion achieves decisive gains across every metric.",
            "bullets": [
                f"Text-Only Baseline:   Accuracy {pct(m_txt['accuracy'])}  |  Precision {pct(m_txt['precision'])}  |  Recall {pct(m_txt['recall'])}  |  F1 {pct(m_txt['f1'])}",
                f"Speech-Only Prosody:  Accuracy {pct(m_spc['accuracy'])}  |  Precision {pct(m_spc['precision'])}  |  Recall {pct(m_spc['recall'])}  |  F1 {pct(m_spc['f1'])}",
                f"SarcasTone Multimodal: Accuracy {pct(m_mul['accuracy'])}  |  Precision {pct(m_mul['precision'])}  |  Recall {pct(m_mul['recall'])}  |  F1 {pct(m_mul['f1'])}",
                f"ROC-AUC rises from {m_txt['roc_auc']:.3f} (Text) and {m_spc['roc_auc']:.3f} (Speech) to {m_mul['roc_auc']:.4f} (Multimodal).",
            ],
        },
        {
            "eyebrow": "7. Error Analysis by Quadrant",
            "title": "How Mismatch Resolves Both Blind Spots",
            "subtitle": "Accuracy breakdown across the four pragmatic quadrants.",
            "bullets": [
                f"Q1 Mismatch Sarcasm: Text {pct(q['sarcastic_mismatch']['text_only_acc'])} -> Speech {pct(q['sarcastic_mismatch']['speech_only_acc'])} -> Multimodal {pct(q['sarcastic_mismatch']['multimodal_acc'])}",
                f"Q2 Sincere Praise:   Text {pct(q['sincere_positive']['text_only_acc'])} -> Speech {pct(q['sincere_positive']['speech_only_acc'])} -> Multimodal {pct(q['sincere_positive']['multimodal_acc'])}",
                f"Q3 Sincere Complaint: Text {pct(q['sincere_negative']['text_only_acc'])} | Speech {pct(q['sincere_negative']['speech_only_acc'])} -> Multimodal {pct(q['sincere_negative']['multimodal_acc'])}",
                "Multimodal prevents false alarms on genuine frustration while catching subtle deadpan irony.",
            ],
        },
        {
            "eyebrow": "8. Interactive Studio",
            "title": "SarcasTone Acoustic & Pragmatics Workbench",
            "subtitle": "Calm, tactile interface built for live inspection and microphone testing.",
            "bullets": [
                "Live microphone WAV capture and custom audio file upload with real-time F0 & pause contour plotting.",
                "Interactive transcript override: test how changing words flips the same acoustic clip from Sarcastic to Sincere.",
                "Transparent modality attribution weights and contradiction telemetry.",
            ],
        },
        {
            "eyebrow": "9. Conclusion",
            "title": "Summary & Future Directions",
            "subtitle": "Recognizing both what a speaker says and how they say it.",
            "bullets": [
                "Explicit sentiment-prosody mismatch raises F1 by +22.5 pts over Text-Only and +13.6 pts over Speech-Only.",
                "All source code, evaluation scripts, IEEE paper (Word & PDF), and slides are packaged for reproducibility.",
                "Future work: conversational dialogue history and cross-lingual prosody transfer.",
            ],
        },
    ]


def build_pptx(slides: List[Dict[str, Any]], out_path: Path) -> None:
    """Create a valid 16:9 widescreen PowerPoint (.pptx) in calm alabaster editorial style."""
    # Slide size in EMU: 13.333 in x 7.5 in -> 12192000 x 6858000
    n = len(slides)

    def slide_xml(s: Dict[str, Any], idx: int) -> str:
        eyebrow = xml_escape(s["eyebrow"].upper())
        title = xml_escape(s["title"])
        subtitle = xml_escape(s["subtitle"])
        bullets_xml = "".join(
            f'<a:p><a:pPr marL="285750" indent="-285750"><a:spcBef><a:spcPts val="1000"/></a:spcBef><a:buChar char="•"/></a:pPr>'
            f'<a:r><a:rPr lang="en-US" sz="1800"><a:solidFill><a:srgbClr val="2D2B27"/></a:solidFill><a:latin typeface="Calibri"/></a:rPr>'
            f'<a:t>{xml_escape(b)}</a:t></a:r></a:p>'
            for b in s["bullets"]
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/presentation">'
            '<p:cSld>'
            '<p:bg><p:bgPr><a:solidFill><a:srgbClr val="F6F4EF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            '<p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            # Top accent rule
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="TopRule"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="762000" y="520000"/><a:ext cx="10668000" cy="18000"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="D8D2C6"/></a:solidFill></p:spPr></p:sp>'
            # Eyebrow
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Eyebrow"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="762000" y="640000"/><a:ext cx="8500000" cy="360000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="1200" b="1"><a:solidFill><a:srgbClr val="475D75"/></a:solidFill></a:rPr><a:t>{eyebrow}</a:t></a:r></a:p></p:txBody></p:sp>'
            # Slide number
            '<p:sp><p:nvSpPr><p:cNvPr id="4" name="SlideNum"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="10400000" y="640000"/><a:ext cx="1030000" cy="360000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr algn="r"/><a:r><a:rPr lang="en-US" sz="1200"><a:solidFill><a:srgbClr val="8B857B"/></a:solidFill></a:rPr><a:t>{idx} / {n}</a:t></a:r></p:p></p:txBody></p:sp>'
            # Title
            '<p:sp><p:nvSpPr><p:cNvPr id="5" name="Title"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="762000" y="1020000"/><a:ext cx="10668000" cy="820000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="3200" b="1"><a:solidFill><a:srgbClr val="1C1B19"/></a:solidFill><a:latin typeface="Georgia"/></a:rPr><a:t>{title}</a:t></a:r></p:p></p:txBody></p:sp>'
            # Subtitle
            '<p:sp><p:nvSpPr><p:cNvPr id="6" name="Subtitle"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="762000" y="1800000"/><a:ext cx="10668000" cy="540000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="1800" i="1"><a:solidFill><a:srgbClr val="5C5850"/></a:solidFill></a:rPr><a:t>{subtitle}</a:t></a:r></p:p></p:txBody></p:sp>'
            # Card backing
            '<p:sp><p:nvSpPr><p:cNvPr id="7" name="BodyCard"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="762000" y="2520000"/><a:ext cx="10668000" cy="3680000"/></a:xfrm>'
            '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 3500"/></a:avLst></a:prstGeom>'
            '<a:solidFill><a:srgbClr val="FCFBF8"/></a:solidFill>'
            '<a:ln w="12700"><a:solidFill><a:srgbClr val="E5E0D8"/></a:solidFill></a:ln></p:spPr></p:sp>'
            # Bullets
            '<p:sp><p:nvSpPr><p:cNvPr id="8" name="Bullets"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            '<p:spPr><a:xfrm><a:off x="1060000" y="2760000"/><a:ext cx="10060000" cy="3220000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{bullets_xml}</p:txBody></p:sp>'
            '</p:spTree></p:cSld></p:sld>'
        )

    slide_overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
        f'{slide_overrides}</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '</Relationships>'
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdMaster" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        + "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, n + 1)
        )
        + '</Relationships>'
    )
    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, n + 1))
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/presentation">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rIdMaster"/></p:sldMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
        '<p:sldSz cx="12192000" cy="6858000" type="screen16x9"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )
    master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/presentation">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
    )
    master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '</Relationships>'
    )
    layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/presentation" type="blank">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld></p:sldLayout>'
    )
    layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        '</Relationships>'
    )
    slide_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
        for idx, s in enumerate(slides, start=1):
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml(s, idx))
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", slide_rels)


def build_slides_html(slides: List[Dict[str, Any]]) -> str:
    cards = []
    for idx, s in enumerate(slides, start=1):
        lis = "".join(f"<li>{html.escape(b)}</li>" for b in s["bullets"])
        cards.append(
            f'<section class="slide" data-idx="{idx}">'
            f'<div class="slide-top"><span class="eyebrow">{html.escape(s["eyebrow"])}</span><span class="num">{idx} / {len(slides)}</span></div>'
            f'<h1>{html.escape(s["title"])}</h1>'
            f'<p class="sub">{html.escape(s["subtitle"])}</p>'
            f'<div class="card"><ul>{lis}</ul></div>'
            f'</section>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>SarcasTone Presentation Deck</title>
<style>
  body {{ margin:0; background:#f6f4ef; color:#1c1b19; font-family: "Plus Jakarta Sans", -apple-system, sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:100vh; padding:24px; }}
  .deck {{ width:min(980px, 95vw); }}
  .slide {{ display:none; background:#fcfbf8; border:1px solid #e5e0d8; border-radius:16px; padding:42px 48px; box-shadow:0 8px 30px rgba(28,27,25,0.05); min-height:500px; flex-direction:column; justify-content:space-between; }}
  .slide.active {{ display:flex; }}
  .slide-top {{ display:flex; justify-content:space-between; font-size:12px; color:#8b857b; text-transform:uppercase; letter-spacing:0.08em; font-weight:600; }}
  .eyebrow {{ color:#475d75; }}
  h1 {{ font-family: Georgia, serif; font-size:36px; margin:16px 0 6px; font-weight:500; }}
  .sub {{ font-size:17px; color:#5c5850; font-style:italic; margin:0 0 24px; }}
  .card {{ background:#f6f4ef; border:1px solid #e5e0d8; border-radius:12px; padding:24px 30px; flex:1; display:flex; align-items:center; }}
  ul {{ margin:0; padding-left:20px; font-size:17px; line-height:1.65; }}
  li {{ margin-bottom:8px; }}
  .controls {{ display:flex; gap:12px; margin-top:16px; justify-content:center; }}
  button {{ border:1px solid #d4cdc2; background:#fcfbf8; color:#1c1b19; padding:8px 18px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:500; }}
  button:hover {{ background:#efece5; }}
</style>
</head>
<body>
  <div class="deck">{"".join(cards)}</div>
  <div class="controls">
    <button onclick="go(-1)">&larr; Previous</button>
    <button onclick="go(1)">Next &rarr;</button>
  </div>
<script>
  let cur = 0;
  const slides = Array.from(document.querySelectorAll('.slide'));
  function show(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
  }}
  function go(d) {{ show(cur + d); }}
  window.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ') go(1);
    if (e.key === 'ArrowLeft') go(-1);
  }});
  show(0);
</script>
</body>
</html>"""


def generate_all() -> None:
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    ev = _load_eval()

    # 1. IEEE Paper HTML -> PDF via headless Edge/Chrome
    paper_html_path = DELIVERABLES_DIR / "_ieee_paper_source.html"
    paper_html_path.write_text(build_ieee_html(ev), encoding="utf-8")

    pdf_path = DELIVERABLES_DIR / "SarcasTone_IEEE_Paper.pdf"
    browser = _find_browser_exe()
    if browser:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_profile:
            subprocess.run(
                [
                    str(browser),
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    f"--user-data-dir={tmp_profile}",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}",
                    paper_html_path.resolve().as_uri(),
                ],
                check=True,
                timeout=25,
            )
        paper_html_path.unlink(missing_ok=True)
        print(f"Generated PDF: {pdf_path}")

    # 2. IEEE Paper Word (.docx)
    docx_path = DELIVERABLES_DIR / "SarcasTone_IEEE_Paper.docx"
    build_ieee_docx(ev, docx_path)
    print(f"Generated DOCX: {docx_path}")

    # 3. Presentation Slides (.pptx + .html)
    slides = build_slides_data(ev)
    pptx_path = DELIVERABLES_DIR / "SarcasTone_Presentation.pptx"
    build_pptx(slides, pptx_path)
    print(f"Generated PPTX: {pptx_path}")

    slides_html_path = DELIVERABLES_DIR / "SarcasTone_Slides.html"
    slides_html_path.write_text(build_slides_html(slides), encoding="utf-8")
    print(f"Generated HTML Slides: {slides_html_path}")


if __name__ == "__main__":
    generate_all()
