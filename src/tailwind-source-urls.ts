const PINNED_TAILWIND_DOCUMENTS = new Set([
  "styling-with-utility-classes.mdx", "responsive-design.mdx", "theme.mdx", "hover-focus-and-other-states.mdx",
  "aspect-ratio.mdx", "columns.mdx", "display.mdx", "box-sizing.mdx", "overflow.mdx", "position.mdx",
  "z-index.mdx", "flex-basis.mdx", "flex-direction.mdx", "flex-wrap.mdx", "flex.mdx", "flex-grow.mdx",
  "flex-shrink.mdx", "grid-template-columns.mdx", "grid-column.mdx", "grid-template-rows.mdx", "grid-row.mdx",
  "grid-auto-flow.mdx", "grid-auto-columns.mdx", "grid-auto-rows.mdx", "gap.mdx", "justify-content.mdx",
  "justify-items.mdx", "justify-self.mdx", "align-content.mdx", "align-items.mdx", "align-self.mdx",
  "place-content.mdx", "place-items.mdx", "place-self.mdx", "padding.mdx", "margin.mdx", "width.mdx",
  "min-width.mdx", "max-width.mdx", "height.mdx", "min-height.mdx", "max-height.mdx", "inline-size.mdx",
  "block-size.mdx", "font-family.mdx", "font-size.mdx", "font-weight.mdx", "letter-spacing.mdx",
  "line-height.mdx", "text-align.mdx", "color.mdx", "text-decoration-line.mdx", "text-transform.mdx",
  "text-overflow.mdx", "text-wrap.mdx", "white-space.mdx",
]);

/** Returns a trusted source link only for paths in the pinned Tailwind docs manifest. */
export function tailwindSourceUrl(source: string): string | undefined {
  if (!PINNED_TAILWIND_DOCUMENTS.has(source)) return undefined;
  const slug = source.slice(0, -".mdx".length);
  return `https://tailwindcss.com/docs/${slug}`;
}
