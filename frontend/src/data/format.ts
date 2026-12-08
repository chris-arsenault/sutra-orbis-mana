const PROSE_EDDA_SLUG =
  /\b(foreword|gylfe_after|brage_after|gylfe_[A-Z]+|brage_[A-Z]+|poet_[a-z]+)\b/g;

function humanizeProseEddaSlug(slug: string): string {
  if (slug === "foreword") return "Foreword";
  if (slug === "gylfe_after") return "Afterword to the Fooling of Gylfe";
  if (slug === "brage_after") return "Afterword to Brage's Talk";
  if (slug.startsWith("gylfe_")) return `The Fooling of Gylfe ${slug.slice(6)}`;
  if (slug.startsWith("brage_")) return `Brage's Talk ${slug.slice(6)}`;
  if (slug.startsWith("poet_")) {
    const rest = slug.slice(5).replace(/_/g, " ");
    return `Poetic Diction: ${rest.charAt(0).toUpperCase()}${rest.slice(1)}`;
  }
  return slug;
}

export function formatSectionLabel(section: string): string {
  return section.replace(PROSE_EDDA_SLUG, humanizeProseEddaSlug);
}

/** Trim a passage opening into a readable headline without cutting mid-word. */
export function storyHeadline(preview: string, fallback: string): string {
  const clean = preview.replace(/\s+/g, " ").trim();
  if (!clean) return fallback;
  if (clean.length <= 92) return clean;
  const cut = clean.slice(0, 92);
  const space = cut.lastIndexOf(" ");
  return (space > 40 ? cut.slice(0, space) : cut) + "…";
}
