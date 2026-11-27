import { RegistrationViewer } from "./registration.js";
import { RemindViewer } from "./remind.js";

const DATA = "data/web";

function renderMath() {
  for (const element of document.querySelectorAll(".math, .math-display")) {
    window.katex.render(element.textContent, element, { displayMode: element.classList.contains("math-display"), throwOnError: true });
  }
}

function bindCopy() {
  const button = document.querySelector(".bibtex .copy");
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(document.querySelector(".bibtex code").textContent);
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1600);
  });
}

async function main() {
  bindCopy();
  if (window.katex) renderMath();
  else window.addEventListener("load", renderMath);
  const manifest = await (await fetch(`${DATA}/manifest.json`)).json();
  new RemindViewer(document.querySelector(".remind-viewer"), manifest, DATA);
  new RegistrationViewer(document.querySelector(".registration-viewer"), manifest, DATA);
}

main();
