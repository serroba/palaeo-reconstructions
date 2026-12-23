const get = (id) => document.getElementById(id);
const slider = document.querySelector("input");
const notes = {
  rest: get("note").textContent,
  idle: "The original idle animation holds the jaw slightly open. A few tooth tips still show with lips.",
  parted:
    "The upper margin lifts as the jaw opens. The joins at the mouth corners still need refinement.",
  gape: "The lips retract and expose the teeth. Only the jaw moves in this study. The tongue and head remain in their idle positions.",
};
const setSplit = () => {
  slider.parentElement.style.setProperty("--split", slider.value + "%");
  slider.setAttribute("aria-valuetext", slider.value + "% current model");
};
slider.addEventListener("input", setSplit);
setSplit();
let revision = 0;
for (const nav of document.querySelectorAll("nav")) {
  nav.addEventListener("click", async (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    const token = ++revision;
    for (const b of nav.children)
      b.setAttribute("aria-pressed", String(b === button));
    const selected = (id) =>
      get(id).querySelector('[aria-pressed="true"]').value;
    const pose = selected("poses");
    const images = ["base", "new"].map((id) => {
      const img = new Image();
      img.src =
        "frames/" + selected("angles") + "-" + pose + "-" + id + ".webp";
      return img;
    });
    try {
      await Promise.all(images.map((img) => img.decode()));
      if (token !== revision) return;
      get("before").src = get("cover").src = images[0].src;
      get("after").src = get("reveal").src = images[1].src;
      get("note").textContent = notes[pose];
    } catch {
      if (token === revision)
        get("note").textContent =
          "The new images could not load. The last pair is still shown.";
    }
  });
}
