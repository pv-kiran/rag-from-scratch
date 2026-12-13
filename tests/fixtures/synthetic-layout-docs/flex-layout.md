## Creating a flex row

A flex container arranges its direct children along one main axis. CSS `display: flex` creates a flex formatting context; the default direction is a row. In Tailwind CSS, `flex` sets `display: flex`, while `flex-row` makes the direction explicit. Use `flex-col` to stack children vertically, or `inline-flex` when the container should participate as an inline-level box.

```html
<nav class="toolbar">
  <a href="/">Home</a>
  <a href="/docs">Docs</a>
  <button type="button">Sign in</button>
</nav>
```

```css
.toolbar {
  display: flex;
  flex-direction: row;
  gap: 1rem;
}
```

The flex container lays out its direct children; nested descendants need their own layout rules if they should also flex.

## Distributing available space

Alignment rules place items at the start, center, end, or with space between them. `justify-content` aligns items along the main axis and `align-items` aligns them along the cross axis. Which physical direction is the main axis depends on `flex-direction`: for a row it is horizontal, and for a column it is vertical.

To center a box horizontally and vertically in a viewport, give its parent a height and center along both axes:

```html
<main class="screen">
  <div class="notice">Centered content</div>
</main>
```

```css
.screen {
  min-height: 100vh;
  display: flex;
  justify-content: center;
  align-items: center;
}
```

The Tailwind equivalent is `flex min-h-screen items-center justify-center`. `items-center` centers along the cross axis; `justify-center` centers along the main axis. For a row, these correspond to vertical and horizontal centering respectively.

## Allowing items to wrap

By default, flex items stay on one line and may become crowded. Set CSS `flex-wrap: wrap` or Tailwind `flex-wrap` to let items move onto another line; use `gap-4` or CSS `gap` for space between them. `flex-nowrap` keeps one line and can cause overflow when content cannot shrink enough.

Flex items can grow or shrink to share available space. Tailwind `grow` allows growth and `shrink-0` prevents shrinking; `flex-1` lets an item grow and shrink while disregarding its initial size when distributing space. For example, a search field can use `flex-1` between a fixed logo and button. Add `min-w-0` when long content inside a flex item should be allowed to shrink rather than overflow. Choose grow and shrink rules based on the content; they are not substitutes for a deliberate minimum width.
