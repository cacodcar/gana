// Keep the destination usable if a remote badge provider is unavailable.
for (const badge of document.querySelectorAll(".g-badges img")) {
  const showLabel = () => badge.replaceWith(badge.alt);
  badge.addEventListener("error", showLabel, { once: true });
  if (badge.complete && !badge.naturalWidth) showLabel();
}
