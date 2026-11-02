#!/usr/bin/env python3
"""
export_clinical_encounters_markdown.py
Exports clinical chatbot encounter logs into richly formatted Markdown documents
optimized for pasting into Google Docs.

Features:
- Splits output by patient into individual files (e.g. exports/clinical_encounters/PEV-01_Cristian_Rodriguez.md).
- Patient Deep Dive at the beginning of each file (Ground truth case sheet, physical exam, lab studies).
- Clickable Table of Contents linking to every consultation.
- Strict page breaks between encounters (<div style="page-break-before: always;"></div> + ---).
- Callout / Blockquote formatted dialogue (Student flush left, Patient indented with icons).
- Chat timeline interleaved with student actions (when they opened Physical Exam or Lab Studies).
- Student's final clinical diagnosis, acute/chronic problems, and requested studies.
- Optional companion HTML file generation for 100% native Google Docs page break pasting.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

def extract_patient_info_only(text: str) -> str:
    """Strips LLM behavioral rules / prompt scaffolding and returns only the patient case info."""
    if not text:
        return ""
    m = re.search(r'(GUION DE LA (?:ENFERMEDAD|CONSULTA PSICOLÓGICA)[\s\S]*)', text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


# Patient loader that loads solely the patient case data without LLM system prompts/rules
def load_clinical_patients() -> Dict[str, Any]:
    """Loads clinical patient raw case data (without LLM behavioral rules / prompt scaffolding)."""
    patients = {}
    base_dir = Path(__file__).resolve().parent / "data" / "clinical_patients"
    for i in range(1, 14):
        mod_name = f"PEV_{i:02d}"
        pid = f"PEV-{i:02d}"
        fpath = base_dir / f"{mod_name}.py"
        if fpath.exists():
            try:
                content = fpath.read_text(encoding="utf-8")
                p_prompt = re.search(r'patient_prompt\s*=\s*"""([\s\S]*?)"""', content)
                p_exam = re.search(r'physical_exam\s*=\s*"""([\s\S]*?)"""', content)
                p_studies = re.search(r'extra_studies\s*=\s*"""([\s\S]*?)"""', content)

                raw_patient_info = p_prompt.group(1).strip() if p_prompt else ""
                exam_val = p_exam.group(1).strip() if p_exam else ""
                studies_val = p_studies.group(1).strip() if p_studies else ""

                name_m = re.search(r"Nombre y Apellido:\s*(.+)", raw_patient_info)
                name_val = name_m.group(1).strip().rstrip(".") if name_m else pid

                class PatientRecord:
                    def __init__(self, p_id, p_name, p_info, p_ex, p_st):
                        self.id = p_id
                        self.name = p_name
                        self.patient_info = p_info
                        self.physical_exam = p_ex
                        self.extra_studies = p_st

                patients[pid] = PatientRecord(pid, name_val, raw_patient_info, exam_val, studies_val)
            except Exception as e:
                print(f"Warning: could not parse {fpath}: {e}", file=sys.stderr)

    return patients


clinical_patients = load_clinical_patients()


PARTICIPANT_AREA_MAP = {
    "ClinicalChatbotMedicalStudent": "Estudiante de medicina",
    "ClinicalChatbotMedicalInTraining": "Médico / Residente",
    "ClinicalChatbotPsychologyStudent": "Estudiante de psicología",
    "ClinicalChatbotPsychologyInTraining": "Lic. en psicología",
}


def sanitize_filename(name: str) -> str:
    """Replaces unsafe filesystem characters with underscores."""
    return re.sub(r'[\\/*?:"<>| ]+', '_', name).strip('_')


def format_timestamp(ts_str: Optional[str], include_date: bool = True) -> str:
    """Formats an ISO timestamp to Argentine standard string (DD/MM/YYYY, HH:MM:SS hs)."""
    if not ts_str:
        return "N/D"
    try:
        dt = datetime.fromisoformat(ts_str)
        if include_date:
            return dt.strftime("%d/%m/%Y %H:%M:%S hs")
        return dt.strftime("%H:%M:%S hs")
    except Exception:
        # Fallback string manipulation if isoformat parsing fails
        if "T" in ts_str:
            d_part, t_part = ts_str.split("T", 1)
            t_clean = t_part.split(".")[0]
            if include_date:
                parts = d_part.split("-")
                if len(parts) == 3:
                    d_clean = f"{parts[2]}/{parts[1]}/{parts[0]}"
                    return f"{d_clean} {t_clean} hs"
            return f"{t_clean} hs"
        return ts_str


class DataLoader:
    """Loads and cross-references encounters, turn timestamps, and student action events."""

    def __init__(self, encounters_path: str, actions_path: str, turns_path: str):
        self.encounters_path = encounters_path
        self.actions_path = actions_path
        self.turns_path = turns_path

    def load_encounters(self) -> List[Dict[str, Any]]:
        encounters = []
        if not os.path.exists(self.encounters_path):
            print(f"Error: encounters file not found at {self.encounters_path}", file=sys.stderr)
            return encounters

        with open(self.encounters_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    encounters.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: JSON decode error at line {line_no} in encounters: {e}", file=sys.stderr)
        return encounters

    def load_actions(self) -> Dict[str, List[Dict[str, Any]]]:
        """Loads and indexes 'open' actions by conversation_id."""
        actions_by_conv = defaultdict(list)
        if not os.path.exists(self.actions_path):
            return actions_by_conv

        with open(self.actions_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    conv_id = rec.get("conversation_id")
                    act = rec.get("action", "")
                    # We focus on the open actions as students frequently do not close the accordion
                    if conv_id and act in ("open_physical_exam", "open_complementary_studies"):
                        actions_by_conv[conv_id].append(rec)
                except json.JSONDecodeError:
                    continue

        # Sort each conversation's actions chronologically
        for conv_id in actions_by_conv:
            actions_by_conv[conv_id].sort(key=lambda x: x.get("timestamp", ""))
        return actions_by_conv

    def load_turn_timestamps(self) -> Dict[str, List[Dict[str, Any]]]:
        """Loads turn records indexed by conversation_id to get per-turn ISO timestamps."""
        turns_by_conv = defaultdict(list)
        if not os.path.exists(self.turns_path):
            return turns_by_conv

        with open(self.turns_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    conv_id = rec.get("conversation_id")
                    if conv_id:
                        turns_by_conv[conv_id].append({
                            "timestamp": rec.get("timestamp", ""),
                            "turn_id": rec.get("turn_id", 0),
                            "message": rec.get("message", ""),
                            "response": rec.get("response", ""),
                        })
                except json.JSONDecodeError:
                    continue

        for conv_id in turns_by_conv:
            turns_by_conv[conv_id].sort(key=lambda x: x.get("timestamp", ""))
        return turns_by_conv


def build_interleaved_timeline(
    encounter_messages: List[Dict[str, Any]],
    turn_records: List[Dict[str, Any]],
    action_records: List[Dict[str, Any]],
    patient_display_name: str,
    interviewer_role: str = "Participante",
) -> str:
    """
    Builds the formatted dialogue timeline, placing open actions chronologically
    between the conversation turns.
    """
    # Group raw encounter messages into conversational turns: (user_msg, assistant_msg)
    turns = []
    i = 0
    while i < len(encounter_messages):
        user_text = ""
        asst_text = ""
        if encounter_messages[i].get("role") == "user":
            user_text = encounter_messages[i].get("content", "").strip()
            i += 1
            if i < len(encounter_messages) and encounter_messages[i].get("role") == "assistant":
                asst_text = encounter_messages[i].get("content", "").strip()
                i += 1
        elif encounter_messages[i].get("role") == "assistant":
            asst_text = encounter_messages[i].get("content", "").strip()
            i += 1
        else:
            i += 1
        if user_text or asst_text:
            turns.append({
                "turn_index": len(turns) + 1,
                "user": user_text,
                "assistant": asst_text,
                "timestamp": None,
            })

    # Associate turn timestamps from turn_records: match by message text first, then index
    used_record_indices = set()
    for turn in turns:
        u_text = turn["user"].strip()
        matched = False
        for r_idx, rec in enumerate(turn_records):
            if r_idx not in used_record_indices and rec.get("message", "").strip() == u_text:
                turn["timestamp"] = rec.get("timestamp")
                used_record_indices.add(r_idx)
                matched = True
                break
        if not matched:
            for r_idx, rec in enumerate(turn_records):
                if r_idx not in used_record_indices:
                    turn["timestamp"] = rec.get("timestamp")
                    used_record_indices.add(r_idx)
                    break

    # Prepare timeline events list
    events = []
    for turn in turns:
        ts = turn["timestamp"] or ""
        events.append({
            "type": "turn",
            "timestamp": ts,
            "data": turn,
        })

    for act in action_records:
        events.append({
            "type": "action",
            "timestamp": act.get("timestamp", ""),
            "data": act,
        })

    # Sort events chronologically by timestamp
    # Stable sort ensures turns before actions if timestamps are identical or empty
    events.sort(key=lambda e: (e["timestamp"] or "9999", 1 if e["type"] == "action" else 0))

    # Icon and role label for the interviewer
    is_psych = "psicolog" in interviewer_role.lower()
    icon = "🧠" if is_psych else "👨‍⚕️"
    speaker_label = f"{icon} {interviewer_role}"

    md_lines = []
    for ev in events:
        if ev["type"] == "action":
            act_data = ev["data"]
            act_type = act_data.get("action")
            act_time = format_timestamp(act_data.get("timestamp"), include_date=False)
            if act_type == "open_physical_exam":
                badge = f"> 👁️ **[{act_time}] Acción:** El participante abrió y consultó el **Examen Físico**"
            elif act_type == "open_complementary_studies":
                badge = f"> 🔬 **[{act_time}] Acción:** El participante abrió y consultó los **Estudios Complementarios**"
            else:
                badge = f"> 📌 **[{act_time}] Acción:** `{act_type}`"
            md_lines.append(f"\n{badge}\n")
        else:
            t = ev["data"]
            turn_time_str = f" *({format_timestamp(t['timestamp'], include_date=False)})*" if t["timestamp"] else ""
            if t["user"]:
                md_lines.append(f"**{speaker_label}{turn_time_str}:**  \n{t['user']}\n")
            if t["assistant"]:
                # Format patient response in an indented blockquote
                asst_lines = t["assistant"].splitlines()
                quoted_asst = "\n> ".join(asst_lines)
                md_lines.append(f"> **🧑 Paciente ({patient_display_name}):**  \n> {quoted_asst}\n")

    return "\n".join(md_lines)


def build_patient_deep_dive(patient_id: str, prompt_text: str, encounters_for_patient: List[Dict[str, Any]]) -> str:
    """Generates the comprehensive patient ground truth vignette and consultation index."""
    patient_obj = clinical_patients.get(patient_id) if clinical_patients else None

    # Get patient case info without LLM behavioral rules / prompt scaffolding
    if patient_obj and getattr(patient_obj, "patient_info", None):
        patient_info = patient_obj.patient_info.strip()
    else:
        patient_info = extract_patient_info_only(prompt_text)

    physical_exam = (patient_obj.physical_exam if patient_obj else "").strip()
    extra_studies = (patient_obj.extra_studies if patient_obj else "").strip()

    name_m = re.search(r"Nombre y Apellido:\s*(.+)", patient_info)
    patient_name = patient_obj.name if (patient_obj and patient_obj.name) else (name_m.group(1).strip().rstrip(".") if name_m else patient_id)

    md = []
    md.append(f"# 📂 Expediente Clínico: {patient_name} ({patient_id})\n")

    md.append("### 📋 Información Clínica del Paciente\n")
    md.append(f"{patient_info}\n")

    if physical_exam:
        md.append("---\n")
        md.append("### 🩺 Examen Físico de Referencia (Disponible en Sistema)\n")
        md.append("*(Información mostrada al participante cuando abrió la pestaña de Examen Físico)*\n")
        md.append(f"```text\n{physical_exam}\n```\n")

    if extra_studies:
        md.append("---\n")
        md.append("### 🔬 Estudios Complementarios de Referencia (Disponibles en Sistema)\n")
        md.append("*(Información mostrada al participante cuando abrió la pestaña de Estudios Complementarios)*\n")
        md.append(f"```text\n{extra_studies}\n```\n")

    # Table of contents for all consultations for this patient (no token_id)
    md.append("---\n")
    md.append(f"### 📑 Índice de Consultas Registradas ({len(encounters_for_patient)} consultas)\n")
    md.append("| # | Fecha y Hora | Turnos | Examen Físico | Estudios Compl. | Diagnóstico del Participante |")
    md.append("| :-: | :--- | :-: | :-: | :-: | :--- |")

    for idx, enc in enumerate(encounters_for_patient, start=1):
        ts_formatted = format_timestamp(enc.get("timestamp"))
        msgs = enc.get("messages", [])
        num_turns = len(msgs) // 2
        eval_data = enc.get("evaluation") or {}
        diag = (eval_data.get("diagnosis") or eval_data.get("diagnostic_hypothesis") or "Sin diagnóstico").replace("\n", " ").strip()
        if len(diag) > 60:
            diag = diag[:57] + "..."

        anchor = f"consulta-{idx}"
        exam_badge = enc.get("_exam_badge", "❓")
        studies_badge = enc.get("_studies_badge", "❓")

        md.append(f"| [{idx}](#{anchor}) | {ts_formatted} | {num_turns} | {exam_badge} | {studies_badge} | {diag} |")

    md.append("\n")
    return "\n".join(md)


def render_consultation_card(
    idx: int,
    encounter: Dict[str, Any],
    turn_records: List[Dict[str, Any]],
    action_records: List[Dict[str, Any]],
    patient_display_name: str,
) -> str:
    """Renders one single consultation with metadata, timeline dialogue, and final evaluation."""
    conv_id = encounter.get("conversation_id", "")
    ts = encounter.get("timestamp", "")
    participant = encounter.get("participant") or {}
    eval_data = encounter.get("evaluation") or {}
    messages = encounter.get("messages") or []

    age = participant.get("age") or "N/D"
    gender = participant.get("gender") or "N/D"
    region = participant.get("region") or "N/D"
    raw_area = participant.get("participant_area") or ""
    area_display = PARTICIPANT_AREA_MAP.get(raw_area, raw_area or "Participante")

    real_exp = participant.get("contact_with_real_patients")
    if real_exp is True:
        exp_display = "Sí (con experiencia clínica real)"
    elif real_exp is False:
        exp_display = "No (sin contacto previo con pacientes reales)"
    else:
        exp_display = "No especificado"

    num_user_msgs = sum(1 for m in messages if m.get("role") == "user")
    num_asst_msgs = sum(1 for m in messages if m.get("role") == "assistant")
    total_turns = len(messages) // 2

    # Check physical exam and complementary studies lookups
    has_exam = any(a.get("action") == "open_physical_exam" for a in action_records)
    has_studies = any(a.get("action") == "open_complementary_studies" for a in action_records)

    exam_count = sum(1 for a in action_records if a.get("action") == "open_physical_exam")
    studies_count = sum(1 for a in action_records if a.get("action") == "open_complementary_studies")

    exam_summary = f"👁️ Consultado ({exam_count} vez/veces)" if has_exam else "❌ No consultado"
    studies_summary = f"🔬 Consultado ({studies_count} vez/veces)" if has_studies else "❌ No consultado"

    anchor = f"consulta-{idx}"

    md = []
    # Strict Page break before every conversation
    md.append('<div style="page-break-before: always;"></div>\n')
    md.append("---\n")
    md.append(f'<a name="{anchor}"></a>')
    md.append(f"# Consulta #{idx}: {patient_display_name}\n")

    md.append("### 📋 Ficha de la Consulta y Participante\n")
    md.append("| Parámetro | Detalle |")
    md.append("| :--- | :--- |")
    md.append(f"| **ID Conversación** | `{conv_id}` |")
    md.append(f"| **Fecha y Hora de Cierre** | {format_timestamp(ts)} |")
    md.append(f"| **Perfil Académico** | {area_display} ({age} años, {gender}, {region}) |")
    md.append(f"| **Experiencia Clínica** | {exp_display} |")
    md.append(f"| **Volumen de Diálogo** | {total_turns} turnos ({num_user_msgs} preguntas, {num_asst_msgs} respuestas) |")
    md.append(f"| **Recursos Consultados** | Examen Físico: {exam_summary} \\| Estudios: {studies_summary} |\n")

    md.append("---\n")
    md.append("### 💬 Diálogo de la Consulta y Línea de Tiempo de Acciones\n")

    timeline_md = build_interleaved_timeline(
        encounter_messages=messages,
        turn_records=turn_records,
        action_records=action_records,
        patient_display_name=patient_display_name,
        interviewer_role=area_display,
    )
    md.append(timeline_md)

    md.append("\n---\n")
    md.append("### 📝 Evaluación y Conclusión Clínica del Participante\n")
    md.append("*(Formulario cargado al finalizar el encuentro)*\n")

    is_psych = "psychology" in raw_area.lower() or "psicología" in raw_area.lower() or any(
        k in eval_data for k in ("consultation_reason", "diagnostic_hypothesis", "psychosocial_factors")
    )

    if is_psych:
        reason = eval_data.get("consultation_reason") or "Sin registrar"
        psychosocial = eval_data.get("psychosocial_factors") or "Sin registrar"
        hypothesis = eval_data.get("diagnostic_hypothesis") or "Sin registrar"
        plan = eval_data.get("therapeutic_plan") or "Sin registrar"

        md.append(f"- **Motivo de Consulta:** {reason}")
        md.append(f"- **Factores Psicosociales:** {psychosocial}")
        md.append(f"- **Hipótesis Diagnóstica:** {hypothesis}")
        md.append(f"- **Plan Terapéutico / Intervención:** {plan}")
    else:
        diagnosis = eval_data.get("diagnosis") or "Sin registrar"
        acute = eval_data.get("acute_problems") or "Sin registrar"
        chronic = eval_data.get("chronic_problems") or "Sin registrar"
        studies = eval_data.get("requested_studies") or "Sin registrar"

        md.append(f"- **Diagnóstico Presuntivo:** {diagnosis}")
        md.append(f"- **Problemas Agudos:** {acute}")
        md.append(f"- **Problemas Crónicos:** {chronic}")
        md.append(f"- **Estudios Solicitados:** {studies}")

    md.append("\n")
    return "\n".join(md)


def inline_markdown_to_html(text: str) -> str:
    """Converts basic markdown inline elements to HTML."""
    text = re.sub(r'\[([^\]]+)\]\((#[^\)]+)\)', r'<a href="\2">\1</a>', text)
    text = re.sub(r'\*\*([^\*]+)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\*([^\*]+)\*', r'<em>\1</em>', text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    return text


def generate_html_wrapper(title: str, markdown_content: str) -> str:
    """Wraps the markdown into clean HTML with CSS print rules for native page breaks."""
    html_lines = []
    in_code = False
    in_table = False

    lines = markdown_content.splitlines()
    for line in lines:
        if line.startswith("```"):
            if in_code:
                html_lines.append("</pre>")
                in_code = False
            else:
                html_lines.append("<pre style='background:#f4f4f4; padding:12px; border-radius:4px; overflow-x:auto;'>")
                in_code = True
            continue

        if in_code:
            html_lines.append(line)
            continue

        if '<div style="page-break-before: always;"></div>' in line:
            html_lines.append('<div class="page-break" style="page-break-before: always; break-before: page;"></div>')
            continue

        if line.startswith("# "):
            html_lines.append(f"<h1 style='color:#2c3e50; border-bottom:2px solid #3498db; padding-bottom:8px;'>{inline_markdown_to_html(line[2:])}</h1>")
        elif line.startswith("## "):
            html_lines.append(f"<h2 style='color:#2980b9; margin-top:24px;'>{inline_markdown_to_html(line[3:])}</h2>")
        elif line.startswith("### "):
            html_lines.append(f"<h3 style='color:#34495e; margin-top:18px;'>{inline_markdown_to_html(line[4:])}</h3>")
        elif line.startswith("---"):
            html_lines.append("<hr style='border: 0; height: 1px; background: #ccc; margin: 24px 0;'>")
        elif line.startswith("> "):
            quote_text = inline_markdown_to_html(line[2:])
            html_lines.append(f"<blockquote style='border-left: 4px solid #3498db; margin: 8px 0; padding: 8px 16px; background: #fdfefe;'>{quote_text}</blockquote>")
        elif line.startswith("|") and line.endswith("|"):
            if not in_table:
                html_lines.append("<table border='1' cellpadding='8' style='border-collapse:collapse; width:100%; margin:16px 0; border:1px solid #ddd;'>")
                in_table = True
            if ":---" in line or "---:" in line or "| ---" in line:
                continue
            cells = [inline_markdown_to_html(c.strip()) for c in line.split("|")[1:-1]]
            row_html = "".join(f"<td>{c}</td>" for c in cells)
            html_lines.append(f"<tr>{row_html}</tr>")
        else:
            if in_table:
                html_lines.append("</table>")
                in_table = False
            if line.strip():
                formatted_p = inline_markdown_to_html(line)
                html_lines.append(f"<p style='margin: 8px 0;'>{formatted_p}</p>")

    if in_table:
        html_lines.append("</table>")

    body_html = "\n".join(html_lines)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; line-height: 1.6; color: #1a1a1a; max-width: 900px; margin: 40px auto; padding: 0 20px; }}
  @media print {{
    .page-break {{ page-break-before: always; break-before: page; }}
  }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
  th {{ background-color: #f2f2f2; }}
  blockquote {{ border-left: 4px solid #3498db; margin-left: 0; padding-left: 16px; color: #2c3e50; background: #fdfefe; }}
  pre {{ background: #f4f4f4; padding: 12px; border-radius: 4px; overflow-x: auto; }}
</style>
</head>
<body>
{body_html}
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description="Export clinical encounters to Markdown for Google Docs.")
    parser.add_argument("--input", default="logs/logs_clinical_encounters.jsonl", help="Path to encounters log.")
    parser.add_argument("--actions", default="logs/logs_clinical_chatbot_actions.jsonl", help="Path to actions log.")
    parser.add_argument("--turns", default="logs/logs_clinical_chatbot.jsonl", help="Path to turn chat log.")
    parser.add_argument("--output-dir", default="exports/clinical_encounters", help="Output directory.")
    parser.add_argument("--patient", default=None, help="Filter for specific patient ID (e.g. PEV-01).")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N encounters.")
    parser.add_argument("--single-file", action="store_true", help="Also generate one combined master markdown file.")
    parser.add_argument("--html", action="store_true", help="Generate companion HTML files for native page break copy-paste.")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading encounters from: {args.input}")
    loader = DataLoader(args.input, args.actions, args.turns)
    all_encounters = loader.load_encounters()
    print(f"Total encounters loaded: {len(all_encounters)}")

    if not all_encounters:
        print("No encounters found to process.")
        return

    print(f"Loading student actions from: {args.actions}")
    actions_by_conv = loader.load_actions()
    print(f"Total conversations with recorded actions: {len(actions_by_conv)}")

    print(f"Loading turn timestamps from: {args.turns}")
    turns_by_conv = loader.load_turn_timestamps()
    print(f"Total conversations with turn records: {len(turns_by_conv)}")

    if args.patient:
        all_encounters = [e for e in all_encounters if str(e.get("patient_id", "")).strip().upper() == args.patient.strip().upper()]
        print(f"Filtered encounters for patient {args.patient}: {len(all_encounters)}")

    if args.limit:
        all_encounters = all_encounters[:args.limit]
        print(f"Limiting to first {args.limit} encounters.")

    # Group encounters by patient_id
    encounters_by_patient = defaultdict(list)
    for enc in all_encounters:
        pid = enc.get("patient_id") or "UNKNOWN"
        encounters_by_patient[pid].append(enc)

    # Pre-calculate resource usage badges for each encounter so they appear in table of contents
    for pid, enc_list in encounters_by_patient.items():
        for enc in enc_list:
            cid = enc.get("conversation_id", "")
            acts = actions_by_conv.get(cid, [])
            has_exam = any(a.get("action") == "open_physical_exam" for a in acts)
            has_studies = any(a.get("action") == "open_complementary_studies" for a in acts)
            enc["_exam_badge"] = "👁️ Sí" if has_exam else "❌ No"
            enc["_studies_badge"] = "🔬 Sí" if has_studies else "❌ No"

    # Master index data collection
    index_summary_rows = []

    # Process each patient group
    sorted_patient_ids = sorted(encounters_by_patient.keys())
    for pid in sorted_patient_ids:
        enc_list = encounters_by_patient[pid]
        # Resolve patient display name
        patient_obj = clinical_patients.get(pid) if clinical_patients else None
        first_prompt = enc_list[0].get("prompt", "")
        name_m = re.search(r"Nombre y Apellido:\s*(.+)", first_prompt)
        patient_name = patient_obj.name if (patient_obj and patient_obj.name) else (name_m.group(1).strip().rstrip(".") if name_m else pid)

        safe_pname = sanitize_filename(patient_name)
        safe_pid = sanitize_filename(pid)
        file_stem = f"{safe_pid}_{safe_pname}"
        md_filename = out_dir / f"{file_stem}.md"

        print(f"Generating patient report: {md_filename.name} ({len(enc_list)} consultations)...")

        doc_parts = []
        # 1. Patient Deep Dive at top
        deep_dive_md = build_patient_deep_dive(pid, first_prompt, enc_list)
        doc_parts.append(deep_dive_md)

        # 2. Each consultation
        for idx, enc in enumerate(enc_list, start=1):
            cid = enc.get("conversation_id", "")
            turn_recs = turns_by_conv.get(cid, [])
            act_recs = actions_by_conv.get(cid, [])
            card_md = render_consultation_card(
                idx=idx,
                encounter=enc,
                turn_records=turn_recs,
                action_records=act_recs,
                patient_display_name=patient_name,
            )
            doc_parts.append(card_md)

        full_md_text = "\n".join(doc_parts)
        with open(md_filename, "w", encoding="utf-8") as f:
            f.write(full_md_text)

        if args.html:
            html_filename = out_dir / f"{file_stem}.html"
            html_text = generate_html_wrapper(f"{pid} - {patient_name}", full_md_text)
            with open(html_filename, "w", encoding="utf-8") as f:
                f.write(html_text)

        index_summary_rows.append((pid, patient_name, len(enc_list), md_filename.name))

    # Generate INDEX.md overview
    index_md = []
    index_md.append("# 🏥 Resumen General de Consultas Clínicas (Taller Clínicas)\n")
    index_md.append(f"- **Total de Consultas Procesadas:** {len(all_encounters)}")
    index_md.append(f"- **Total de Pacientes Únicos:** {len(sorted_patient_ids)}")
    index_md.append(f"- **Fecha de Generación:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S hs')}\n")
    index_md.append("### 📑 Expedientes por Paciente\n")
    index_md.append("| Paciente ID | Nombre del Paciente | Consultas Registradas | Archivo Markdown |")
    index_md.append("| :--- | :--- | :-: | :--- |")
    for pid, pname, count, fname in index_summary_rows:
        index_md.append(f"| **{pid}** | {pname} | {count} consultas | [{fname}](./{fname}) |")
    index_md.append("\n---\n")
    index_md.append("*Documentos generados listos para importar o copiar y pegar en Google Docs.*")

    index_path = out_dir / "INDEX.md"
    with open(index_path, "w", encoding="utf-8") as f:
        f.write("\n".join(index_md))
    print(f"Master index generated at: {index_path}")

    # Generate single master file if requested
    if args.single_file:
        master_path = out_dir / "encounters_all.md"
        print(f"Generating single consolidated file: {master_path.name}...")
        master_parts = [f"# Expediente Consolidado Completo — Todas las Consultas ({len(all_encounters)})\n"]
        for pid in sorted_patient_ids:
            safe_pname = sanitize_filename(clinical_patients[pid].name if (clinical_patients and pid in clinical_patients and clinical_patients[pid].name) else pid)
            fname = f"{sanitize_filename(pid)}_{safe_pname}.md"
            fpath = out_dir / fname
            if fpath.exists():
                with open(fpath, "r", encoding="utf-8") as f:
                    master_parts.append(f.read())
        with open(master_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(master_parts))
        print(f"Consolidated file written: {master_path}")

    print("\n✅ Export completed successfully!")


if __name__ == "__main__":
    main()
