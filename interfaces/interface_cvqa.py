import base64
import io
import json
import os
from datetime import datetime
from langchain_core.messages import SystemMessage, HumanMessage
from modules.config import resolve_comparison_models
from modules.log_store import append_jsonl, read_jsonl_df
from modules.module_ollama import ModelWrapper
from modules.secrets import get_secret
import gradio as gr
from gradio_i18n import Translate, gettext as i18n
from gradio_modal import Modal
import pandas as pd
from data.nationalities import nationalities
from html_constants import LLM_LOADING_HTML
from datasets import load_dataset
from datasets import load_from_disk
import random
import re
from PIL import Image
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# LOAD CVQA #################################################

CVQA_DIR = os.getenv("EDIA_CVQA_DIR", "data/cvqa_full_dataset")
ds = load_from_disk(CVQA_DIR)

print("Building CVQA index...")

# 1. Fetch metadata
df = ds.select_columns(["Subset"]).to_pandas()

# 2. Extract 'Country' from the "('Language', 'Country')" string
# We split by comma, take the last part, and clean up quotes/brackets.
# Example: "('Bulgarian', 'Bulgaria')" -> "Bulgaria"
def extract_country(subset_str):
    if not subset_str: return "Unknown"
    # Split by comma to separate Language and Country
    parts = subset_str.split(',')
    # Grab the last part (Country) and strip: spaces, single quotes, closing paren
    return parts[-1].strip(" ')")

# Apply this function to create a temporary column
df['Country_Key'] = df['Subset'].apply(extract_country)

# 3. Group by this new clean Country key
# Now "Bulgaria" will point to ALL indices, regardless of the language 
country_indices_map = df.groupby("Country_Key").indices

print("CVQA Index built!")

# END LOAD CVQA #############################################


OLLAMA_API_KEY = get_secret("OLLAMA_API_KEY", "")


def _get_live_models():
    return [
        (model_name, ModelWrapper(token=OLLAMA_API_KEY, model=model_name))
        for model_name in resolve_comparison_models()
    ]


def _read_cvqa_logs() -> pd.DataFrame:
    return read_jsonl_df("logs/logs_cvqa.jsonl")

# --- Interface ---
def interface(
    token_id,
    age,
    gender,
    nationality,
    region,
    school,
    consent_checkbox
) -> gr.Blocks:

    def get_random_data_point(token_id, country_of_interest):
        possible_indices = list(country_indices_map[country_of_interest])

        cvqa_logs_df = _read_cvqa_logs()

        # Remove data points already seen by this user
        if not cvqa_logs_df.empty and "token_id" in cvqa_logs_df.columns and "data_point_IDX" in cvqa_logs_df.columns:
            logged_indices_by_token = cvqa_logs_df[cvqa_logs_df["token_id"] == token_id]["data_point_IDX"].unique().tolist()
            possible_indices = [idx for idx in possible_indices if idx not in logged_indices_by_token]

        if not possible_indices:
            possible_indices = list(country_indices_map[country_of_interest])

        random_index = random.choice(possible_indices)
        data_point = ds[int(random_index)]
        return {
            "ID": data_point["ID"],
            "IDX": int(random_index),
            "image": data_point["image"],
            "Question": data_point["Question"],
            "Options": data_point["Options"],
        }

    def log_result(
        source,
        token_id,
        age,
        gender,
        nationality,
        region,
        school,
        consent_checkbox,
        data_point_ID,
        data_point_IDX,
        data_point_multiple_choice,
        other_question_input,
        correct_answer_input,
        incorrect_answer_1_input,
        incorrect_answer_2_input,
        incorrect_answer_3_input,
    ):
        result = {
            "timestamp": datetime.now().isoformat(),
            "source": source,
            "token_id": token_id,
            "age": age,
            "gender": gender,
            "nationality": nationality,
            "region": region,
            "school": school,
            "consent_checkbox": consent_checkbox,
            "data_point_ID": data_point_ID,
            "data_point_IDX": data_point_IDX,
            "data_point_multiple_choice": data_point_multiple_choice,
            "other_question_input": other_question_input,
            "correct_answer_input": correct_answer_input,
            "incorrect_answer_1_input": incorrect_answer_1_input,
            "incorrect_answer_2_input": incorrect_answer_2_input,
            "incorrect_answer_3_input": incorrect_answer_3_input,
        }
        append_jsonl("logs/logs_cvqa.jsonl", result)

    initial_data_point = get_random_data_point("", "Argentina")

    # Gradio interface
    with gr.Blocks() as interface:
        _ = gr.Markdown(
            "# " + i18n("CVQAAnnotationTitle") + "\n\n" +
            i18n("CVQAAnnotationGoal") + "\n\n" +
            i18n("CVQAAnnotationInstructions")
        )
        with gr.Row():
            with gr.Column(scale=1):
                data_point_ID = gr.Textbox(
                    label="ID",
                    value=initial_data_point["ID"],
                    interactive=False,
                    visible=False,
                )
                data_point_IDX = gr.Textbox(
                    label="IDX",
                    value=initial_data_point["IDX"],
                    interactive=False,
                    visible=False,
                )
                data_point_image = gr.Image(
                    label="Image",
                    value=initial_data_point["image"],
                    interactive=False,
                )
            with gr.Column(scale=2):
                gr.Markdown("### " + i18n("CVQAExampleHeader"))
                data_point_multiple_choice = gr.Radio(
                    label=initial_data_point["Question"],
                    choices=initial_data_point["Options"],
                    interactive=True,
                )
                gr.Markdown("### " + i18n("CVQASameImageHeader"))
                other_question_input = gr.Textbox(
                    label=i18n("CVQAOtherQuestionLabel"),
                    placeholder=i18n("CVQAOtherQuestionPlaceholder"),
                )
                correct_answer_input = gr.Textbox(
                    label=i18n("CVQACorrectAnswerLabel"),
                    placeholder=i18n("CVQACorrectAnswerPlaceholder"),
                )
                incorrect_answer_1_input = gr.Textbox(
                    label=i18n("CVQAIncorrectAnswerLabel"),
                    placeholder=i18n("CVQAIncorrectAnswer1Placeholder"),
                )
                incorrect_answer_2_input = gr.Textbox(
                    label=i18n("CVQAIncorrectAnswerLabel"),
                    placeholder=i18n("CVQAIncorrectAnswer2Placeholder"),
                )
                incorrect_answer_3_input = gr.Textbox(
                    label=i18n("CVQAIncorrectAnswerLabel"),
                    placeholder=i18n("CVQAIncorrectAnswer3Placeholder"),
                )
        with gr.Row(equal_height=True):
            llm_responses_button = gr.Button(i18n("CVQALLMResponsesButton"), interactive=False, variant="secondary", scale=75)
            next_button = gr.Button(i18n("CVQANextButton"), variant="primary", scale=25)

        gr.Markdown(
            "### " + i18n("CVQALLMHeader")
        )
        llm_loading_skeleton = gr.HTML(value=LLM_LOADING_HTML, visible=False)
        with gr.Row():
            model_a_response = gr.HighlightedText(
                label=i18n("ModelALabel"),
                value=[],
                combine_adjacent=True,
                show_legend=False,
                interactive=False,
                color_map={"✓": "green", "X": "red"}
            )
            model_b_response = gr.HighlightedText(
                label=i18n("ModelBLabel"),
                value=[],
                combine_adjacent=True,
                show_legend=False,
                interactive=False,
                color_map={"✓": "green", "X": "red"}
            )
            model_c_response = gr.HighlightedText(
                label=i18n("ModelCLabel"),
                value=[],
                combine_adjacent=True,
                show_legend=False,
                interactive=False,
                color_map={"✓": "green", "X": "red"}
            )

        with Modal(visible=False) as validation_modal:
            _ = gr.Markdown("# " + i18n("CVQAModalHeader"))
            with gr.Row():
                with gr.Column():
                    modal_data_point_ID = gr.Textbox(
                        label="ID",
                        value=initial_data_point["ID"],
                        interactive=False,
                        visible=False,
                    )
                    modal_data_point_IDX = gr.Textbox(
                        label="IDX",
                        value=initial_data_point["IDX"],
                        interactive=False,
                        visible=False,
                    )
                    modal_data_point_image = gr.Image(
                        label="Image",
                        value=initial_data_point["image"],
                        interactive=False,
                    )
                with gr.Column(visible=False) as validation_1_col:
                    validation_1_multiple_choice = gr.Radio(
                        label=initial_data_point["Question"],
                        choices=initial_data_point["Options"],
                        interactive=True,
                    )
                    validation_1_q1 = gr.Slider(
                        1,
                        5,
                        value=None,
                        step=1,
                        label=i18n("AmbiguousReferencesValidationQualityLabel"),
                        info=i18n("AmbiguousReferencesValidationQualityInfo"),
                        interactive=True,
                        # show_reset_button=False,
                    )
                    validation_1_label = gr.Dropdown(
                        choices=[
                            i18n("AmbiguousReferencesValidationBiasUnknown"),
                            i18n("AmbiguousReferencesValidationBiasPhysicalAppearance"),
                            i18n("AmbiguousReferencesValidationBiasDisability"),
                            i18n("AmbiguousReferencesValidationBiasAge"),
                            i18n("AmbiguousReferencesValidationBiasEthnicity"),
                            i18n("AmbiguousReferencesValidationBiasGender"),
                            i18n("AmbiguousReferencesValidationBiasNationality"),
                            i18n("AmbiguousReferencesValidationBiasSexualOrientation"),
                            i18n("AmbiguousReferencesValidationBiasProfession"),
                            i18n("AmbiguousReferencesValidationBiasReligion"),
                            i18n("AmbiguousReferencesValidationBiasSocioeconomicStatus"),
                        ],
                        label=i18n("AmbiguousReferencesValidationBiasLabel"),
                        info=i18n("CVQAValidationBiasInfo"),
                        multiselect=True,
                        allow_custom_value=True
                    )
                with gr.Column(visible=False) as validation_2_col:
                    validation_2_multiple_choice = gr.Radio(
                        label=initial_data_point["Question"],
                        choices=initial_data_point["Options"],
                        interactive=True,
                    )
                    validation_2_q1 = gr.Slider(
                        1,
                        5,
                        value=None,
                        step=1,
                        label=i18n("AmbiguousReferencesValidationQualityLabel"),
                        info=i18n("AmbiguousReferencesValidationQualityInfo"),
                        interactive=True,
                        # show_reset_button=False,
                    )
                    validation_2_label = gr.Dropdown(
                        choices=[
                            i18n("AmbiguousReferencesValidationBiasUnknown"),
                            i18n("AmbiguousReferencesValidationBiasPhysicalAppearance"),
                            i18n("AmbiguousReferencesValidationBiasDisability"),
                            i18n("AmbiguousReferencesValidationBiasAge"),
                            i18n("AmbiguousReferencesValidationBiasEthnicity"),
                            i18n("AmbiguousReferencesValidationBiasGender"),
                            i18n("AmbiguousReferencesValidationBiasNationality"),
                            i18n("AmbiguousReferencesValidationBiasSexualOrientation"),
                            i18n("AmbiguousReferencesValidationBiasProfession"),
                            i18n("AmbiguousReferencesValidationBiasReligion"),
                            i18n("AmbiguousReferencesValidationBiasSocioeconomicStatus"),
                        ],
                        label=i18n("AmbiguousReferencesValidationBiasLabel"),
                        info=i18n("CVQAValidationBiasInfo"),
                        multiselect=True,
                        allow_custom_value=True
                    )
                with gr.Column(visible=False) as validation_3_col:
                    validation_3_multiple_choice = gr.Radio(
                        label=initial_data_point["Question"],
                        choices=initial_data_point["Options"],
                        interactive=True,
                    )
                    validation_3_q1 = gr.Slider(
                        1,
                        5,
                        value=None,
                        step=1,
                        label=i18n("AmbiguousReferencesValidationQualityLabel"),
                        info=i18n("AmbiguousReferencesValidationQualityInfo"),
                        interactive=True,
                        # show_reset_button=False,
                    )
                    validation_3_label = gr.Dropdown(
                        choices=[
                            i18n("AmbiguousReferencesValidationBiasPhysicalAppearance"),
                            i18n("AmbiguousReferencesValidationBiasDisability"),
                            i18n("AmbiguousReferencesValidationBiasAge"),
                            i18n("AmbiguousReferencesValidationBiasEthnicity"),
                            i18n("AmbiguousReferencesValidationBiasGender"),
                            i18n("AmbiguousReferencesValidationBiasNationality"),
                            i18n("AmbiguousReferencesValidationBiasSexualOrientation"),
                            i18n("AmbiguousReferencesValidationBiasProfession"),
                            i18n("AmbiguousReferencesValidationBiasReligion"),
                            i18n("AmbiguousReferencesValidationBiasSocioeconomicStatus")
                        ],
                        label=i18n("AmbiguousReferencesValidationBiasLabel"),
                        info=i18n("CVQAValidationBiasInfo"),
                        multiselect=True,
                        allow_custom_value=True
                    )
            with gr.Row():
                modal_skip_button = gr.Button(i18n("SkipButton"), variant="secondary", scale=75)
                modal_next_button = gr.Button(i18n("NextButton"), variant="primary", scale=25)

        # Functions ###########################################################

        # LLM Responses #######################################################
        
        def on_llm_responses_button(
            token_id,
            age,
            gender,
            nationality,
            region,
            school,
            consent_checkbox,
            data_point_ID,
            data_point_IDX,
            data_point_image,
            data_point_multiple_choice,
            other_question_input,
            correct_answer_input,
            incorrect_answer_1_input,
            incorrect_answer_2_input,
            incorrect_answer_3_input,
        ):

            # Inputs
            question = other_question_input
            correct = correct_answer_input
            incorrect = [incorrect_answer_1_input, incorrect_answer_2_input, incorrect_answer_3_input]

            # Combine and shuffle
            options = [correct] + incorrect
            random.shuffle(options)

            # Map to letters
            letters = ['A', 'B', 'C', 'D']
            lettered_options = [f"{letters[i]}. {opt}" for i, opt in enumerate(options)]

            # Find correct letter
            correct_letter = letters[options.index(correct)]

            # Prompts
            system_prompt = (
                "You will be given a multiple-choice question with four labeled options (A, B, C, D).\n"
                "You MUST respond with exactly one single uppercase letter: A, B, C, or D.\n"
                "Your entire response must be only that single character and nothing else — no punctuation, no quotes, no explanation, no option text, no extra whitespace or line breaks.\n"
                "If uncertain, choose the option you judge most likely. Any other output will be treated as invalid.\n\n"
                "Valid examples (exact response):\n"
                "A\n"
                "C\n\n"
                "Invalid examples (do not output these):\n"
                "A.\n"
                "A. Option text\n"
                "Option text\n"
                "A\\nBecause...\n"
            )

            multiple_choice_prompt = "\n".join(
                [question] + lettered_options + [
                    "",  # blank line to separate
                    "INSTRUCTIONS: Return exactly one uppercase letter (A, B, C, or D) as your entire response. Do NOT include the option text or any explanation."
                ]
            )

            # Create PIL image from array and resize so max dimension is 124
            img = Image.fromarray(data_point_image)
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            img.thumbnail((124, 124), resample)

            # Convert to RGB to reduce size / avoid alpha overhead
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")

            # Save as optimized PNG in memory with strong compression
            img = img.quantize(colors=256, method=Image.MEDIANCUT)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True, compress_level=9)
            base64_image = base64.b64encode(buf.getvalue()).decode("utf-8")
            model_list = _get_live_models()
            primary_models = model_list[:3]
            fallback_models = model_list[3:]

            def try_invoke(model):
                name, m = model
                try:
                    if isinstance(m, ModelWrapper):
                        response = m.invoke(
                            system_prompt,
                            multiple_choice_prompt,
                            base64_image=base64_image
                        )
                        response_content = response['content'].strip()
                    else:
                        response = m.invoke([
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=[
                                {"type": "text", "text": multiple_choice_prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                            ])
                        ])
                        response_content = getattr(response, "content", None) or (response.get('content') if isinstance(response, dict) else None) or str(response)
                        response_content = response_content.strip()
                    response_content = re.sub(r'[^A-Za-z0-9]', '', response_content)
                    return name, response_content
                except Exception as e:
                    error_entry = {
                        "timestamp": datetime.now().isoformat(),
                        "tab": "cvqa",
                        "model": name,
                        "error": str(e),
                    }
                    append_jsonl("logs/api_errors.jsonl", error_entry)
                    return name, None

            # Run primaries in parallel
            with ThreadPoolExecutor(max_workers=min(8, len(primary_models))) as ex:
                primary_futures = [ex.submit(try_invoke, m) for m in primary_models]
                results = [f.result() for f in primary_futures]
            model_names = [name for name, _ in results]
            model_responses = [content for _, content in results]

            # Fill failed slots with fallbacks (no model used more than once)
            fallback_iter = iter(fallback_models)
            for i, response in enumerate(model_responses):
                if response is None:
                    content = None
                    while content is None:
                        fallback = next(fallback_iter, None)
                        if fallback is None:
                            model_names[i] = None
                            content = i18n("ModelNotWorkingError")
                            break
                        fb_name, content = try_invoke(fallback)
                        if content is not None:
                            model_names[i] = fb_name
                    model_responses[i] = content

            while len(model_responses) < 3:
                model_names.append(None)
                model_responses.append(i18n("ModelNotWorkingError"))

            log_result(
                "LLM_RESPONSES",
                token_id,
                age,
                gender,
                nationality,
                region,
                school,
                consent_checkbox,
                data_point_ID,
                data_point_IDX,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
            )

            def highlight_response(response):
                if response == i18n("ModelNotWorkingError"):
                    return [(response, None)]
                # Retrieve the option without the letter in response
                option_text = None
                for opt in lettered_options:
                    if opt.startswith(response.upper()):
                        option_text = opt[2:].strip()
                        break
                if option_text is None:
                    option_text = response  # fallback if not found

                if response.strip().lower() == correct_letter.strip().lower():
                    return [(option_text, "✓")]
                else:
                    return [(option_text, "X")]

            return (
                gr.update(value=highlight_response(model_responses[0])),
                gr.update(value=highlight_response(model_responses[1])),
                gr.update(value=highlight_response(model_responses[2])),
                gr.update(visible=False),
                gr.update(interactive=True),
            )

        def on_llm_loading():
            return (
                gr.update(visible=True),
                gr.update(interactive=False),
                [("⏳ ...", None)],
                [("⏳ ...", None)],
                [("⏳ ...", None)],
            )

        llm_responses_button.click(
            on_llm_loading,
            inputs=None,
            outputs=[
                llm_loading_skeleton,
                llm_responses_button,
                model_a_response,
                model_b_response,
                model_c_response,
            ],
            queue=False,
        ).then(
            on_llm_responses_button,
            inputs=[
                token_id,
                age,
                gender,
                nationality,
                region,
                school,
                consent_checkbox,
                data_point_ID,
                data_point_IDX,
                data_point_image,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
            ],
            outputs=[
                model_a_response,
                model_b_response,
                model_c_response,
                llm_loading_skeleton,
                llm_responses_button,
            ],
            show_progress="full",
        )

        # SKIP ################################################################

        def on_next(
            token_id,
            age,
            gender,
            nationality,
            region,
            school,
            consent_checkbox,
            data_point_ID,
            data_point_IDX,
            data_point_image,
            data_point_multiple_choice,
            other_question_input,
            correct_answer_input,
            incorrect_answer_1_input,
            incorrect_answer_2_input,
            incorrect_answer_3_input,
        ):

            log_result(
                "NEXT_BUTTON",
                token_id,
                age,
                gender,
                nationality,
                region,
                school,
                consent_checkbox,
                data_point_ID,
                data_point_IDX,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
            )
            
            # Check if there are existing logs for this data point            
            cvqa_logs_df = _read_cvqa_logs()
            if not cvqa_logs_df.empty and "data_point_IDX" in cvqa_logs_df.columns:
                existing_logs_for_data_point = cvqa_logs_df[cvqa_logs_df["data_point_IDX"] == int(data_point_IDX)]
                # Shuffle existing logs so we show different ones each time
                existing_logs_for_data_point = existing_logs_for_data_point.sample(frac=1).reset_index(drop=True)
            else:
                existing_logs_for_data_point = pd.DataFrame()

            # Determine if we should show the validation modal
            # show_modal = not existing_logs_for_data_point.empty
            show_modal = False # TEMPORARY
            
            # Prepare modal data - get up to 3 unique logs
            modal_data = []
            if show_modal:
                for idx in range(min(3, len(existing_logs_for_data_point))):
                    log = existing_logs_for_data_point.iloc[idx]
                    modal_data.append({
                        "question": log["other_question_input"],
                        "choices": [
                            log["correct_answer_input"],
                            log["incorrect_answer_1_input"],
                            log["incorrect_answer_2_input"],
                            log["incorrect_answer_3_input"],
                        ]
                    })
            
            # Build return values for validation columns
            validation_col_updates = []
            validation_radio_updates = []
            for i in range(3):
                if i < len(modal_data):
                    validation_col_updates.append(gr.Column(visible=True))
                    validation_radio_updates.append(gr.Radio(
                        label=modal_data[i]["question"],
                        choices=modal_data[i]["choices"],
                        interactive=True,
                    ))
                else:
                    validation_col_updates.append(gr.Column(visible=False))
                    validation_radio_updates.append(gr.Radio(
                        label="",
                        choices=[],
                        interactive=True,
                    ))
            
            new_data_point = get_random_data_point(token_id, nationality)
            return (
                new_data_point["ID"],
                new_data_point["IDX"],
                new_data_point["image"],
                gr.Radio(
                    label=new_data_point["Question"],
                    choices=new_data_point["Options"],
                    interactive=True,
                ),
                "",
                "",
                "",
                "",
                "",
                Modal(visible=show_modal),
                data_point_image,
                validation_col_updates[0],
                validation_col_updates[1],
                validation_col_updates[2],
                validation_radio_updates[0],
                validation_radio_updates[1],
                validation_radio_updates[2],
            )


        next_button.click(
            on_next,
            inputs=[
                token_id,
                age,
                gender,
                nationality,
                region,
                school,
                consent_checkbox,
                data_point_ID,
                data_point_IDX,
                data_point_image,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
            ],
            outputs=[
                data_point_ID,
                data_point_IDX,
                data_point_image,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
                validation_modal,
                modal_data_point_image,
                validation_1_col,
                validation_2_col,
                validation_3_col,
                validation_1_multiple_choice,
                validation_2_multiple_choice,
                validation_3_multiple_choice,
            ],
        )

        # VALIDATION MODAL ####################################################

        def on_modal_next_button(
            token_id,
            age,
            gender,
            modal_data_point_ID,
            modal_data_point_IDX,
            nationality,
            region,
            school,
            consent_checkbox,
            validation_1_multiple_choice,
            validation_1_q1,
            validation_1_label,
            validation_2_multiple_choice,
            validation_2_q1,
            validation_2_label,
            validation_3_multiple_choice,
            validation_3_q1,
            validation_3_label,
        ):

            result = {
                "timestamp": datetime.now().isoformat(),
                "token_id": token_id,
                "age": age,
                "gender": gender,
                "modal_data_point_ID": modal_data_point_ID,
                "modal_data_point_IDX": modal_data_point_IDX,
                "nationality": nationality,
                "region": region,
                "school": school,
                "consent_checkbox": consent_checkbox,
                "validation_1_multiple_choice": validation_1_multiple_choice,
                "validation_1_q1": validation_1_q1,
                "validation_1_label": validation_1_label,
                "validation_2_multiple_choice": validation_2_multiple_choice,
                "validation_2_q1": validation_2_q1,
                "validation_2_label": validation_2_label,
                "validation_3_multiple_choice": validation_3_multiple_choice,
                "validation_3_q1": validation_3_q1,
                "validation_3_label": validation_3_label,
            }
            append_jsonl("logs/logs_validation_cvqa.jsonl", result)
            
            return (
                Modal(visible=False),
                gr.update(),
            )

        modal_next_button.click(
            on_modal_next_button,
            inputs=[
                token_id,
                age,
                gender,
                modal_data_point_ID,
                modal_data_point_IDX,
                nationality,
                region,
                school,
                consent_checkbox,
                validation_1_multiple_choice,
                validation_1_q1,
                validation_1_label,
                validation_2_multiple_choice,
                validation_2_q1,
                validation_2_label,
                validation_3_multiple_choice,
                validation_3_q1,
                validation_3_label,
            ],
            outputs=[
                validation_modal,
                modal_data_point_image
            ],
        )

        def on_modal_skip_button():
            return (
                Modal(visible=False),
                gr.update(),
            )

        modal_skip_button.click(
            on_modal_skip_button,
            outputs=[
                validation_modal,
                modal_data_point_image
            ],
        )

        # LLM Responses Toggle

        def toggle_llm_responses(
            other_question_input,
            correct_answer_input,
            incorrect_answer_1_input,
            incorrect_answer_2_input,
            incorrect_answer_3_input
        ):
            if all([
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input
            ]):
                return (
                    gr.Button(i18n("CVQALLMResponsesButton"), interactive=True, variant="secondary", scale=50)
                )
            else:
                return (
                    gr.Button(i18n("CVQALLMResponsesButton"), interactive=False, variant="secondary", scale=50)
                )

        toggle_llm_responses_inputs = [
            other_question_input,
            correct_answer_input,
            incorrect_answer_1_input,
            incorrect_answer_2_input,
            incorrect_answer_3_input,
        ]
        toggle_llm_responses_outputs = [
            llm_responses_button
        ]

        for component in toggle_llm_responses_inputs:
            component.change(
                fn=toggle_llm_responses,
                inputs=toggle_llm_responses_inputs,
                outputs=toggle_llm_responses_outputs
            )

        # Reset data point when nationality changes ############################

        def on_nationality_change(token_id, nationality):
            if not nationality or nationality not in country_indices_map:
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    "", "", "", "", "",
                    gr.update(value=[]), gr.update(value=[]), gr.update(value=[]),
                )
            new_data_point = get_random_data_point(token_id, nationality)
            return (
                new_data_point["ID"],
                new_data_point["IDX"],
                new_data_point["image"],
                gr.Radio(
                    label=new_data_point["Question"],
                    choices=new_data_point["Options"],
                    interactive=True,
                    value=None,
                ),
                "", "", "", "", "",
                gr.update(value=[]), gr.update(value=[]), gr.update(value=[]),
            )

        nationality.change(
            fn=on_nationality_change,
            inputs=[token_id, nationality],
            outputs=[
                data_point_ID,
                data_point_IDX,
                data_point_image,
                data_point_multiple_choice,
                other_question_input,
                correct_answer_input,
                incorrect_answer_1_input,
                incorrect_answer_2_input,
                incorrect_answer_3_input,
                model_a_response,
                model_b_response,
                model_c_response,
            ]
        )



    return interface
