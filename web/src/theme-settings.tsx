import { useState } from "react";
import { Section } from "./components";
import { getTheme, setTheme, themes } from "./theme";

export function ThemeSettings() {
  const [selected, setSelected] = useState(getTheme);
  return (
    <Section title="Appearance">
      <fieldset className="theme-grid">
        <legend className="sr-only">Theme</legend>
        {themes.map((theme) => (
          <label
            key={theme.id}
            className="theme-card"
            data-selected={selected === theme.id}
          >
            <input
              type="radio"
              name="theme"
              value={theme.id}
              aria-labelledby={"theme-name-" + theme.id}
              aria-describedby={"theme-description-" + theme.id}
              checked={selected === theme.id}
              onChange={() => {
                setTheme(theme.id);
                setSelected(theme.id);
              }}
            />
            <span
              className="theme-preview"
              data-theme-preview={theme.id}
              aria-hidden="true"
            />
            <span className="theme-card-copy">
              <strong id={"theme-name-" + theme.id}>{theme.name}</strong>
              <small id={"theme-description-" + theme.id}>
                {theme.description}
              </small>
            </span>
          </label>
        ))}
      </fieldset>
    </Section>
  );
}
