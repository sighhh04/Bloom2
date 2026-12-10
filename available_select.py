"""Accessible dropdown with support for disabling individual options."""

import streamlit.components.v2 as components


_select = components.component(
    "available_select",
    html="""
        <label id="label" for="choice"></label>
        <button id="choice" type="button" role="combobox" aria-haspopup="listbox"
                aria-expanded="false" aria-controls="choices" aria-labelledby="label value">
            <span id="value"></span><span class="chevron" aria-hidden="true"></span>
        </button>
        <div id="choices" class="menu" role="listbox" aria-labelledby="label"
             tabindex="-1" popover="manual" hidden></div>
    """,
    css="""
        :host { display: block; font-family: var(--st-font, sans-serif); }
        [hidden] { display: none !important; }
        label { display: block; font-size: 0.95rem; font-weight: 600; line-height: 1.6; margin-bottom: 8px;
                color: var(--st-text-color, #16201B); }
        button { box-sizing: border-box; width: 100%; min-width: 0; height: 40px;
                 padding: 0 12px; border: 1px solid transparent; border-radius: 8px;
                 display: flex; align-items: center; justify-content: space-between; gap: 12px;
                 font: inherit; font-size: 1rem; text-align: left; cursor: pointer;
                 color: var(--st-text-color, #16201B);
                 background: var(--st-secondary-background-color, #F0F2F6); }
        #value { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        button:focus-visible, button[aria-expanded="true"] {
            outline: none; border-color: var(--st-primary-color, #2E7D4F);
        }
        .chevron { width: 6px; height: 6px; flex-shrink: 0; margin-right: 3px;
                   border-right: 2px solid currentColor; border-bottom: 2px solid currentColor;
                   transform: rotate(45deg) translateY(-2px); }
        .menu { position: fixed; inset: auto; margin: 0; box-sizing: border-box;
                padding: 8px 0; border: 1px solid #E6E9E7; border-radius: 8px;
                background: var(--st-background-color, white); color: var(--st-text-color, #16201B);
                box-shadow: 0 4px 16px #00000026; z-index: 100000;
                overflow-y: auto; overscroll-behavior: contain; outline: none;
                font-family: var(--st-font, sans-serif); font-size: 1rem; }
        .option { padding: 10px 12px; line-height: 1.4; cursor: pointer; }
        .option[aria-selected="true"], .option.active,
        .option:not([aria-disabled="true"]):hover {
            background: var(--st-secondary-background-color, #F0F2F6);
        }
        .option[aria-disabled="true"] { color: #9AA39E; cursor: not-allowed; }
    """,
    js="""
        export default function({ data, parentElement, setTriggerValue }) {
            const label = parentElement.querySelector('#label');
            const button = parentElement.querySelector('#choice');
            const value = parentElement.querySelector('#value');
            const menu = parentElement.querySelector('#choices');
            label.textContent = data.label;
            value.textContent = data.options.find(item => item.value === data.value)?.label || '';
            let open = false;
            let active = -1;
            let search = '';
            let searchTime = 0;
            const enabled = data.options.map((item, i) => item.disabled ? -1 : i).filter(i => i >= 0);
            const rows = data.options.map((item, i) => {
                const option = document.createElement('div');
                option.id = `option-${i}`;
                option.className = 'option';
                option.setAttribute('role', 'option');
                option.setAttribute('aria-selected', String(item.value === data.value));
                option.setAttribute('aria-disabled', String(item.disabled));
                option.textContent = item.label;
                if (item.disabled) option.title = 'Not enough data for this combination';
                option.onclick = () => choose(i);
                return option;
            });
            menu.replaceChildren(...rows);

            function activate(i) {
                if (i < 0 || data.options[i].disabled) return;
                active = i;
                rows.forEach((row, index) => row.classList.toggle('active', index === i));
                menu.setAttribute('aria-activedescendant', rows[i].id);
                rows[i].scrollIntoView({block: 'nearest'});
            }
            function close(restoreFocus = false) {
                if (!open) return;
                open = false;
                if (menu.hidePopover) menu.hidePopover();
                menu.hidden = true;
                button.setAttribute('aria-expanded', 'false');
                if (restoreFocus) button.focus();
            }
            function show() {
                if (open) return;
                open = true;
                search = '';
                menu.hidden = false;
                if (menu.showPopover) menu.showPopover();
                const rect = button.getBoundingClientRect();
                const below = window.innerHeight - rect.bottom - 8;
                const above = rect.top - 8;
                const upward = below < Math.min(300, menu.scrollHeight) && above > below;
                const height = Math.min(300, upward ? above : below);
                const width = Math.min(Math.max(rect.width, 200), window.innerWidth - 16);
                menu.style.width = `${width}px`;
                menu.style.maxHeight = `${Math.max(40, height)}px`;
                menu.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - width - 8))}px`;
                menu.style.top = `${upward ? Math.max(8, rect.top - Math.min(menu.scrollHeight, height) - 4) : rect.bottom + 4}px`;
                button.setAttribute('aria-expanded', 'true');
                menu.focus();
                activate(data.options.findIndex(item => item.value === data.value && !item.disabled));
                if (active < 0) activate(enabled[0] ?? -1);
            }
            function choose(i) {
                if (data.options[i].disabled) return;
                value.textContent = data.options[i].label;
                close(true);
                if (data.options[i].value !== data.value) setTriggerValue('value', data.options[i].value);
            }
            function onKey(event) {
                if (event.key === 'Tab') { close(); return; }
                if (event.key === 'Escape') { event.preventDefault(); close(true); return; }
                if (['ArrowDown', 'ArrowUp', 'Home', 'End', 'Enter', ' '].includes(event.key)) {
                    event.preventDefault();
                    if (!open) { show(); return; }
                    if (event.key === 'Enter' || event.key === ' ') { if (active >= 0) choose(active); return; }
                    const position = enabled.indexOf(active);
                    if (event.key === 'Home') activate(enabled[0] ?? -1);
                    else if (event.key === 'End') activate(enabled.at(-1) ?? -1);
                    else activate(enabled[(position + (event.key === 'ArrowDown' ? 1 : -1) + enabled.length) % enabled.length] ?? -1);
                } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
                    event.preventDefault();
                    show();
                    const now = Date.now();
                    search = now - searchTime < 600 ? search + event.key.toLowerCase() : event.key.toLowerCase();
                    searchTime = now;
                    const match = enabled.find(i => data.options[i].label.toLowerCase().startsWith(search));
                    if (match !== undefined) activate(match);
                }
            }
            const outside = event => {
                const path = event.composedPath();
                if (!path.includes(button) && !path.includes(menu)) close();
            };
            const onScroll = event => { if (!event.composedPath().includes(menu)) close(); };
            const onResize = () => close();
            button.onclick = () => open ? close(true) : show();
            button.onkeydown = onKey;
            menu.onkeydown = onKey;
            document.addEventListener('pointerdown', outside, true);
            window.addEventListener('scroll', onScroll, true);
            window.addEventListener('resize', onResize);
            return () => {
                close();
                button.onclick = button.onkeydown = menu.onkeydown = null;
                document.removeEventListener('pointerdown', outside, true);
                window.removeEventListener('scroll', onScroll, true);
                window.removeEventListener('resize', onResize);
            };
        }
    """,
)


def available_select(label, options, value, *, key, on_change):
    return _select(
        key=key,
        data={"label": label, "options": options, "value": value},
        on_value_change=on_change,
    )
