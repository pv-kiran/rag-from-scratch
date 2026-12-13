## Starting with a narrow viewport

A mobile-first layout begins with the smallest supported viewport and adds changes when the content has room. In Tailwind CSS, unprefixed utilities apply at every size; breakpoint-prefixed utilities such as `md:grid-cols-2` apply at that breakpoint and larger. Thus use unprefixed classes for the narrow layout, then override them for wider screens.

```html
<!-- In the document <head>: -->
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- In the document body: -->
<section class="grid grid-cols-1 gap-4">
  <article>First card</article>
  <article>Second card</article>
</section>
```

The viewport meta element lets mobile browsers use the device width as the layout viewport. Without it, responsive CSS may be evaluated against a wider virtual viewport.

## Choosing breakpoint conditions

Choose a breakpoint where the content needs a different arrangement, rather than assigning classes based only on a device name. In the default Tailwind CSS v4 theme, `sm`, `md`, `lg`, `xl`, and `2xl` begin at 40rem, 48rem, 64rem, 80rem, and 96rem. A prefix such as `md:` applies the selected utility at the medium breakpoint and above, not only on medium-sized devices. Breakpoint values can be customized in a project theme.

CSS media queries express the same mobile-first pattern. For example, start with a single column and add columns at a minimum width:

```css
.cards { display: grid; grid-template-columns: 1fr; }
@media (min-width: 48rem) {
  .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
```

## Adapting columns at larger widths

Responsive grids can add columns as available width grows: `grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3`. A flex row can instead wrap naturally with `flex flex-wrap`, or switch from a vertical stack to a row using `flex flex-col md:flex-row`. The prefixes change only the selected utilities; other unprefixed classes remain active.

Spacing can also respond to width. For example, `gap-4 md:gap-6` uses a smaller gap by default and a larger one from the medium breakpoint upward; `p-4 md:p-6` does the same for padding. Keep readable spacing at every size and check that long labels or cards do not force overflow. These examples are ordinary HTML class attributes and do not require a component framework.
