# Disease Detector: Design Direction

## Concept: The Triage Sheet

The interface behaves like a well-designed paper intake chart: warm bone stock, ink-black
type, hairline rules, and one clinical vermilion signal reserved for action and urgency.
The form and the readout sit side by side as two sheets on a desk, not as floating glass
cards on a dark gradient.

## Principles

- **Type does the work.** Archivo (variable grotesk) carries display and body copy.
  IBM Plex Mono carries labels, confidence readings, and small annotations. Local WOFF2
  files, no remote font requests.
- **One accent, earned.** Vermilion `#B23A24` marks primary action, the triage signal,
  and focus rings. Triage states use tinted clinical notes with strong text contrast.
- **Flat and legible.** No glass blur, no gradient blobs, no glow, no pill soup, no
  decorative step numbers. Square-ish 2-3px corners, 1px rules, crisp paper surfaces.
- **Motion only where it reads.** Hero and result blocks settle with short transforms.
  Confidence bars draw once. Nothing loops or pulses. Reduced-motion users see the
  final state immediately.
- **Real copy.** Plain clinical language, active voice, no em dashes, no marketing
  filler, no second-person hype.

## System

| Token | Value | Use |
|---|---|---|
| Paper | `#F2EFE5` | App background |
| Sheet | `#FBF9F2` | Intake and readout sheets |
| Ink | `#141816` | Primary text, primary button fill |
| Muted | `#5A625B` | Secondary copy, labels (5.5:1 on paper) |
| Rule | `#9A9282` | Borders and dividers |
| Signal | `#B23A24` | Primary action, focus, emphasis (5.2:1 on paper) |
| Care | `#1D5943` | Self-care state text |
| Warn | `#7A4E00` | Clinician-visit state text |
| Urgent | `#6E1D0F` on `#F3DDD5` | Urgent state text on tint |

Spacing runs on a 4px base. Body copy is 16px minimum with 1.55-1.65 line height.
Buttons and clickable rows are at least 44px tall. Mobile breakpoint is 768px with a
single column and no horizontal overflow.

## Experience

1. **Masthead**: compact split hero. Large statement on the left, plain-language
   explanation and a four-cell spec table on the right.
2. **Intake sheet (left)**: plain-language textarea, four ruled quick-start rows,
   optional manual symptom picker in an expander, solid ink primary action, quiet reset.
3. **Triage sheet (right)**: empty state reads as a spec legend. Result leads with the
   triage note, then closest match with confidence ruler, other possibilities, detected
   symptoms, follow-up questions, and two guidance expanders.
4. **Transcript**: compact intake log below the form, keeping the structured assistant
   reply available without duplicating the visual hierarchy of the readout.

## Accessibility

- Single visible h1. Section titles are h2. Buttons and inputs keep accessible names.
- Visible 2px focus outline with offset on every interactive control.
- Hover states change surface and position, not color alone.
- `prefers-reduced-motion: reduce` removes animations and transitions; no content is
  hidden at rest.
- No em or en dashes in visible copy.
- WCAG AA contrast for all text and state colors.
