## Defining a grid container

CSS Grid lays items out in two dimensions: rows and columns. Put `display: grid` on a parent, define tracks, and place child elements in the resulting cells. Grid is useful for card collections and page areas that need both horizontal and vertical alignment. The following is a small, complete HTML and CSS example:

```html
<main class="product-grid">
  <article>First item</article>
  <article>Second item</article>
  <article>Third item</article>
</main>
```

```css
.product-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1rem;
}
```

In Tailwind CSS, `grid` sets `display: grid`; `grid-cols-3` creates three equal flexible columns; and `gap-4` adds spacing between both rows and columns. Grid arranges direct children of the grid container, so place the layout classes on their shared parent.

## Choosing track sizes

Grid tracks can use fixed lengths, flexible fractions, or minimum and maximum bounds. Flexible tracks share the space left after fixed tracks have been allocated. For three equal columns, CSS can use `repeat(3, minmax(0, 1fr))`; in Tailwind CSS use `grid-cols-3`. `minmax(0, 1fr)` allows a track to shrink below its min-content size, which helps long content avoid forcing the whole grid wider.

Rows can also be defined explicitly. For example, `grid-template-rows: auto 1fr` makes the first row fit its content and lets the second row take the remaining height when the grid container has a constrained height. Tailwind's `grid-rows-2` creates two equal explicit rows. Use explicit row sizing only when the container's height and the desired row behavior are understood.

## Placing items across tracks

An item can occupy one cell or span several rows and columns. CSS uses `grid-column: span 2` or `grid-row: span 2`; Tailwind provides `col-span-2` and `row-span-2`. For example, a featured card can use `col-span-2` inside a three-column grid while other cards occupy one column. A span needs enough tracks in the grid or implicit grid to place the item.

Use `gap`, `column-gap`, or `row-gap` in CSS for spacing. Tailwind's `gap-4`, `gap-x-4`, and `gap-y-4` set both gaps, only the column gap, or only the row gap. To center each item inside its grid cell, use CSS `place-items: center` or Tailwind `place-items-center`; this aligns items on both grid axes. To center the grid as a whole, size the grid and use container alignment such as `justify-content` and `align-content` instead.
