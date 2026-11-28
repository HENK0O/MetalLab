export const themes = [
  {
    id: "dusk",
    name: "Dusk",
    description: "Graphite, lavender and terracotta.",
    base: "#151517",
    scheme: "dark",
  },
  {
    id: "ember",
    name: "Ember",
    description: "Espresso, copper and rose.",
    base: "#181313",
    scheme: "dark",
  },
  {
    id: "ocean",
    name: "Ocean",
    description: "Midnight navy, sea glass and cobalt.",
    base: "#11161e",
    scheme: "dark",
  },
  {
    id: "orchid",
    name: "Orchid",
    description: "Aubergine, lilac and raspberry.",
    base: "#18131c",
    scheme: "dark",
  },
  {
    id: "aurora",
    name: "Aurora",
    description: "Deep pine, teal and violet.",
    base: "#111916",
    scheme: "dark",
  },
  {
    id: "daybreak",
    name: "Daybreak",
    description: "Porcelain, periwinkle and peach.",
    base: "#f7f5f8",
    scheme: "light",
  },
] as const;

export type ThemeId = (typeof themes)[number]["id"];

const storageKey = "metallab.theme";
const defaultTheme = themes[0];

function applyTheme(id: string | null) {
  const theme = themes.find((candidate) => candidate.id === id) ?? defaultTheme;
  document.documentElement.dataset.theme = theme.id;
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", theme.base);
  document
    .querySelector('meta[name="color-scheme"]')
    ?.setAttribute("content", theme.scheme);
}

export function getTheme(): ThemeId {
  return (
    themes.find((theme) => theme.id === document.documentElement.dataset.theme)
      ?.id ?? defaultTheme.id
  );
}

export function setTheme(theme: ThemeId) {
  applyTheme(theme);
  try {
    localStorage.setItem(storageKey, theme);
  } catch {
    // The selected palette remains applied when browser storage is unavailable.
  }
}

export function restoreTheme() {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(storageKey);
  } catch {
    // Storage can be unavailable in a private or restricted browser context.
  }
  applyTheme(saved);
}
