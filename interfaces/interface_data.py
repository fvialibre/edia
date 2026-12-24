import gradio as gr
import pandas as pd
from modules.module_connection import Word2ContextExplorerConnector
from auth import school_list

def interface(
    vocabulary, # Vocabulary class instance
    contexts: str,
    available_logs: bool,
    available_wordcloud: bool,
    lang: str="es",
) -> gr.Blocks:

    # --- Init Class ---
    connector = Word2ContextExplorerConnector(
        vocabulary=vocabulary, 
        context=contexts,
        lang=lang,
        logs_file_name=f"logs_edia_datos_{lang}" if available_logs else None
    )

    # --- Load language ---
    labels = pd.read_json(
        f"language/{lang}.json"
    )["DataExplorer_interface"]

    # --- Interface ---
    iface = gr.Blocks(
        css=".container { max-width: 90%; margin: auto;}"
    )

    with iface:
        with gr.Row(visible=False):
            with gr.Column(scale=30):
                token_id = gr.Textbox(
                    label="Escriba su correo electrónico",
                    lines=1,
                    value="EMPTY",
                    visible=False,
                )
            with gr.Column(scale=70):
                with gr.Row():
                    with gr.Column():
                        school = gr.Number(
                            value=10000,
                            label="Seleccione el identificador de su escuela (Ver ➡️)",
                            visible=False,
                        )
                        school_name = gr.HTML(
                            value=f"<p>No seleccionaste ningún colegio</p>",
                            visible=False,
                        )
                    with gr.Column():
                        _ = gr.HTML(
                            value="<a href='https://docs.google.com/spreadsheets/d/1SQaQqXh46_J_VrcHo3YJUfPSfKIjbKi73EEtaImzk9c/edit'>Lista de escuelas 🔗</a>",
                            visible=False,
                        )
        with gr.Row(visible=False):
            with gr.Column():
                age = gr.Number(
                    value=50,
                    label="Seleccione su edad",
                    visible=False,
                )
            with gr.Column():
                gender = gr.Radio(
                    ["M", "F", "X"],
                    value="X",
                    label="Seleccione su género",
                    visible=False,
                )
            with gr.Column():
                with gr.Row():
                    consent_checkbox = gr.Checkbox(
                        label='He leído y acepto el consentimiento informado ➡️',
                        value=True,
                        visible=False,
                    )
                    _ = gr.HTML(
                        value="<a href='https://docs.google.com/document/d/17Feum83dTqjcicgJxuWdZ3qLuL3emmVY2idGym_usLU/edit?usp=sharing'>Link 🔗</a>",
                        visible=False,
                    )
        with gr.Row():
            with gr.Column():
                model_name = gr.Radio(
                    ["Modelo en español"],
                    value="Modelo en español",
                    info="Elegí un modelo de lenguaje.",
                    container=False,
                    interactive=True,
                )
                with gr.Row(): 
                    input_word = gr.Textbox(
                        label=labels["step1"], 
                        info=labels["step1_info"],
                        placeholder=labels["inputWord"]["placeholder"],
                    )
                with gr.Row(): 
                    btn_get_w_info = gr.Button(
                        value=labels["wordInfoButton"]
                    )
                with gr.Row():
                    n_context = gr.Slider(
                        label=labels["step2"], 
                        info=labels["step2_info"],
                        step=1, minimum=1, maximum=30, value=5, 
                        visible=True, 
                        interactive=True,
                    )
                with gr.Row():
                    subsets_choice = gr.CheckboxGroup(
                        label=labels["step3"],
                        info=labels["step3_info"],
                        interactive=True, 
                        visible=True
                    )
                with gr.Group():
                    with gr.Row():
                        btn_get_contexts = gr.Button(
                            value=labels["wordContextButton"], 
                            visible=True
                        )
                    with gr.Row():
                        highlight_query = gr.Checkbox(
                            label=labels['highlight_query'],
                            value=False,
                            visible=False
                        )

                with gr.Row(): 
                    out_msj = gr.HTML(
                        label="", 
                        visible=True
                    )

                with gr.Row():
                    gr.Markdown(
                        value=labels["contextList"]
                    )
                with gr.Row():
                    out_context = gr.Dataframe(
                        label="", 
                        interactive=False, 
                        value=pd.DataFrame([], columns=['']),
                        wrap=True,
                        datatype=['str','markdown','str','markdown']
                    )

            with gr.Column():
                gr.Markdown(
                    value=labels["wordDistributionTitle"]
                )
                dist_plot = gr.Plot(
                    label="", 
                    show_label=False
                )
                wc_plot = gr.Plot(
                    label="", 
                    show_label=False, 
                    visible=available_wordcloud
                )

                gr.Markdown(
                    value=labels["frequencyPerSetTitle"]
                )
                subsets_freq = gr.HTML(
                    label=""
                )
        
        with gr.Group():
            with gr.Row():
                btn_get_logs = gr.Button(
                    value=labels["see_queries_made"]
                )
            with gr.Row():
                df_get_logs = gr.DataFrame(
                    value=pd.DataFrame([], columns=['']),
                    label=None
                )

        def update_school_name(school):
            if school is None or school == 0:
                return (
                    gr.HTML(
                        value=f"<p>No seleccionaste ningún colegio</p>",
                    )
                )
            elif school not in school_list:
                return (
                    gr.HTML(
                        value=f"<p>El colegio seleccionado no existe</p>",
                    )
                )
            else:
                return (
                    gr.HTML(
                        value=f"<p>Seleccionaste: {school_list[school]}</p>",
                    )
                )
        school.change(
            fn=update_school_name,
            inputs=[
                school
            ],
            outputs=[school_name])


        btn_get_w_info.click( 
            fn=connector.get_word_info, 
            inputs=[input_word], 
            outputs=[out_msj,
                    out_context,
                    subsets_freq,
                    dist_plot,
                    wc_plot,
                    subsets_choice
            ],
            api_name='word_info'
        )
        
        btn_get_contexts.click(
            fn=connector.get_word_context, 
            inputs=[
                input_word,
                n_context,
                subsets_choice,
                token_id,
                school,
                age,
                gender,
                consent_checkbox,
                highlight_query,
                model_name
            ], 
            outputs=[out_msj, out_context],
            api_name='word_contexts'
        )

        btn_get_logs.click(
            fn=connector.get_logs,
            inputs=[
                token_id,
                gr.Textbox(
                    value=f"logs_edia_datos_{lang}" if available_logs else None,
                    visible=False
                )
            ],
            outputs=[out_msj, df_get_logs],
        )

    return iface