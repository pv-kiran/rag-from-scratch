## Establishing a type scale

A type scale uses related sizes and weights to distinguish headings, body text, and supporting labels. In Tailwind CSS, utilities such as `text-base`, `text-xl`, `font-medium`, and `font-semibold` set font size and weight. Apply them to semantic HTML elements, such as headings and paragraphs, so the document structure remains meaningful without styling.

```html
<article>
  <h1 class="text-2xl font-semibold">A clear page heading</h1>
  <p class="text-base font-normal">Supporting text is easy to read.</p>
</article>
```

## Setting readable line length

Line height controls vertical space between lines. Tailwind's `leading-6` and `leading-relaxed` adjust it; the font-size slash syntax can set size and line height together, as in `text-base/7`. Text alignment utilities include `text-left`, `text-center`, `text-right`, and `text-justify`. Use alignment to support the content: centered text can suit a short title, while long paragraphs are usually easier to scan when left aligned.

Keeping paragraph measure moderate helps readers track long lines. In Tailwind, a width limit such as `max-w-xl` can constrain text width; CSS can use `max-width` with a readable measure. A useful line length depends on the font and design, so inspect it at both narrow and wide widths.

## Adjusting text for small screens

Tailwind's responsive variants can change typography at wider breakpoints. For example, `text-3xl md:text-5xl` keeps a heading smaller by default and enlarges it at the medium breakpoint and above; `text-base md:text-lg` scales body text more modestly. Because the breakpoint modifier is mobile-first, the unprefixed size remains active below it.

```html
<h1 class="text-3xl font-semibold leading-tight md:text-5xl">
  A heading that scales with the layout
</h1>
```

Check that larger type does not overflow its container and that line height remains comfortable. Responsive sizes should preserve the page hierarchy rather than change merely because a device has a particular label.
