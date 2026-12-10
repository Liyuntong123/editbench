CSS = """
.gradio-container {
    width: 100% !important;
    max-width: 1920px !important;
    margin: 0 auto !important;
    padding: 14px clamp(12px, 2vw, 32px) 26px !important;
}
.gradio-container .main.app {
    width: 100% !important;
    max-width: 1920px !important;
    margin: 0 !important;
    padding: 0 !important;
}
#hero-banner {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    margin: 0 0 14px !important;
    border-radius: 16px;
    overflow: hidden;
    background: var(--background-fill-secondary);
}
#hero-banner .image-frame {
    width: 100% !important;
    height: 360px !important;
}
#hero-banner img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover;
    object-position: center;
}
#lab-header { display: flex; align-items: center; justify-content: space-between;
    gap: 14px; padding: 2px 0 14px; border-bottom: 1px solid var(--border-color-primary); }
#lab-header .brand-logo {
    width: 56px !important;
    min-width: 56px !important;
    height: 56px !important;
    border-radius: 14px;
    overflow: hidden;
}
#lab-header .brand-logo img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover;
}
#lab-header .brand-copy h1 { margin: 0; font-size: clamp(28px, 3.2vw, 40px);
    line-height: 1.05; font-weight: 750; letter-spacing: -.055em; }
#lab-header p { margin: 6px 0 0; color: var(--body-text-color-subdued); }
#lab-header a { color: var(--body-text-color); font-weight: 650; text-underline-offset: .28em; }
#lab-header .examples-link { margin-left: auto; align-self: center; }
#edit-selectors, #dataset-location { gap: 14px; }
#dataset-location { align-items: flex-end; }
#load-dataset { min-height: 40px; }
#dataset-status p { margin: 0; }
#workspace { display: grid; grid-template-columns: minmax(0, 1fr) minmax(320px, 400px);
    align-items: start; gap: 18px; }
#source-and-prompts { align-items: flex-start; gap: 18px; }
.lab-card {
    border: 1px solid var(--border-color-primary); border-radius: 14px;
    background: var(--block-background-fill); padding: 18px;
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
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); align-items: stretch;
    min-width: 0 !important; gap: 10px; background: transparent; border: 0;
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
#examples { gap: 10px; }
#examples h2 { margin: 0; font-size: 18px; letter-spacing: -.023em; }
#examples .example-head {
    display: grid;
    grid-template-columns: 96px minmax(0, 1fr) minmax(0, 1fr) 72px;
    gap: 14px;
    align-items: center;
}
#examples .example-row {
    display: grid;
    grid-template-columns: 96px minmax(0, 1fr) 72px;
    gap: 14px;
    align-items: center;
}
#examples .example-row > .form {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 14px;
    width: 100% !important;
    background: transparent !important;
    border: 0 !important;
    padding: 0 !important;
}
#examples .example-head {
    padding: 0 4px 7px;
    color: var(--body-text-color-subdued);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
}
#examples .example-row {
    padding: 10px 4px;
    border-top: 1px solid var(--border-color-primary);
}
#examples .example-row:hover { background: var(--background-fill-secondary); }
#examples .example-image {
    width: 96px !important;
    min-width: 96px !important;
    height: 84px !important;
}
#examples .example-image img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover;
    border-radius: 8px;
}
#examples .example-prompt { width: 100% !important; min-width: 0 !important; }
#examples .example-prompt .form {
    width: 100% !important;
    background: transparent !important;
    border: 0 !important;
    padding: 0 !important;
}
#examples .example-prompt textarea {
    width: 100% !important;
    max-width: 100% !important;
    background: transparent !important;
    border: 0 !important;
    padding: 5px 7px !important;
    resize: none !important;
}
#examples .example-load { min-height: 36px; }
@media (max-width: 920px) {
    #workspace { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 620px) {
    .gradio-container { padding-top: 12px !important; }
    #hero-banner .image-frame, #hero-banner img { height: 190px !important; }
    #lab-header { gap: 10px; }
    #lab-header .examples-link { display: none; }
    .lab-card { padding: 12px; }
    #workspace, #source-and-prompts { gap: 12px; }
    #source-and-prompts { flex-direction: column; }
    #source-preview, #source-and-prompts > .form { width: 100%; }
    .field-row > .form { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 720px) {
    #examples .example-head { display: none; }
    #examples .example-row {
        grid-template-columns: 84px minmax(0, 1fr) 64px;
        gap: 10px;
    }
    #examples .example-row > .form { grid-template-columns: minmax(0, 1fr); gap: 8px; }
    #examples .example-row > :nth-child(1) { grid-column: 1; grid-row: 1 / span 2; }
    #examples .example-row > :nth-child(2) { grid-column: 2; grid-row: 1; }
    #examples .example-row > :nth-child(3) { grid-column: 3; grid-row: 1 / span 2; }
    #examples .example-image { width: 84px !important; min-width: 84px !important; }
}
@media (max-width: 520px) {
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
