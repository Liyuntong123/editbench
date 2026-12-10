CSS = """
.gradio-container {
    max-width: 1536px !important;
    margin: 0 auto !important;
    padding: 16px clamp(16px, 3vw, 48px) 26px !important;
}
#lab-header { display: flex; align-items: flex-end; justify-content: space-between;
    gap: 16px; padding: 2px 0 11px; border-bottom: 1px solid var(--border-color-primary); }
#lab-header h1 { margin: 0; font-size: clamp(31px, 3.6vw, 44px);
    line-height: 1.05; font-weight: 750; letter-spacing: -.055em; }
#lab-header p { margin: 8px 0 0; color: var(--body-text-color-subdued); }
#lab-header a { color: var(--body-text-color); font-weight: 650; text-underline-offset: .28em; }
#edit-selectors, #dataset-location { gap: 10px; }
#dataset-location { align-items: flex-end; }
#load-dataset { min-height: 40px; }
#dataset-status p { margin: 0; }
#workspace { display: grid; grid-template-columns: minmax(0, 1fr) minmax(265px, 350px);
    align-items: start; gap: 14px; }
#source-and-prompts { align-items: flex-start; gap: 14px; }
.lab-card {
    border: 1px solid var(--border-color-primary); border-radius: 14px;
    background: var(--block-background-fill); padding: 15px;
    box-shadow: 0 2px 8px rgb(42 35 28 / .045);
}
.panel-heading h2 { margin: 0 !important; font-size: 18px !important; letter-spacing: -.023em; }
#source-preview { gap: 6px; }
#source-preview h3 { font-size: .9rem; font-weight: 650; margin: 0; }
#source-image, #edited-image { border-radius: 9px; overflow: hidden; background: var(--background-fill-secondary); }
#parameters { border-top: 1px solid var(--border-color-primary); padding-top: 12px; gap: 7px; }
#parameters-heading { align-items: center; gap: 8px; }
#parameters-heading > .form { background: transparent; border: 0; justify-content: flex-end; }
#active-preset, #parameters .parameter-group, #source-and-prompts #blend-words { display: none; }
#seed { max-width: 155px; }
.field-row > .form {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); align-items: stretch;
    min-width: 0 !important; gap: 7px; background: transparent; border: 0;
}
.parameter-slider {
    min-width: 0 !important; border: 1px solid var(--block-border-color); border-radius: 8px;
}
.parameter-slider > .wrap:not([data-testid]) {
    height: 100%; display: flex; flex-direction: column; justify-content: space-between;
}
.parameter-slider .head { min-height: 2.4em; align-items: center; gap: 5px; }
.parameter-slider .head label { min-width: 0; }
.parameter-slider .head [data-testid="block-info"] { display: block; padding: 0; line-height: 1.25; }
.parameter-slider .head input[type="number"] { width: 3.25rem; min-width: 0; padding-inline: 5px; }
.parameter-checkbox { grid-column: 1 / -1; }
#actions { align-items: stretch; gap: 8px; }
#run-edit { min-height: 44px; font-weight: 700; }
#run-details { color: var(--body-text-color); border-top: 1px solid var(--border-color-primary); padding: 11px 1px 0; }
#run-details p { margin: 0; }
#run-details .run-name { font-weight: 700; }
#run-details dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(83px, 1fr)); gap: 8px; margin: 8px 0 0; }
#run-details dt { color: var(--body-text-color-subdued); font-size: .82rem; }
#run-details dd { margin: 0; font-variant-numeric: tabular-nums; font-weight: 650; }
#run-details details { margin: 12px 0 0; }
#run-details summary { cursor: pointer; font-size: .87rem; font-weight: 650; }
#run-details code { font-variant-numeric: tabular-nums; }
#examples { gap: 8px; }
#examples h2 { margin: 0; font-size: 18px; letter-spacing: -.023em; }
#examples-gallery { border-radius: 10px; overflow: hidden; }
@media (max-width: 920px) {
    #workspace { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 620px) {
    .gradio-container { padding-top: 16px !important; }
    .lab-card { padding: 11px; }
    #workspace, #source-and-prompts { gap: 10px; }
    .field-row > .form { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 370px) {
    .field-row > .form { grid-template-columns: minmax(0, 1fr); }
}
"""


def model_styles(configs):
    # Keep fields mounted so switching presets preserves user edits.
    rules = []
    for index, config in enumerate(configs.values()):
        active = f'.gradio-container:has(#active-preset [data-preset="{index}"])'
        rules.append(f"{active} #parameters #parameters-{index} {{ display: flex; }}")
        if "blend_words" in config["conditions"]:
            rules.append(f"{active} #source-and-prompts #blend-words {{ display: block; }}")
    return "\n".join(rules)
