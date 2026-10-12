export function mathjaxConfig(requireRange) {
  return {
    startup: { typeset: false },
    svg: { fontCache: "none" },
    loader: { load: [], require: requireRange },
    options: {
      enableEnrichment: false,
      enableSpeech: false,
      enableBraille: false,
      enableExplorer: false,
      menuOptions: {
        settings: {
          enrich: false,
          speech: false,
          braille: false,
          collapsible: false,
          assistiveMml: false,
          inTabOrder: false,
        },
      },
    },
  };
}

const MEMBERS = {
  mathjax: (lib) =>
    typeof lib.mathml2svg === "function" &&
    typeof lib.startup?.adaptor === "object" &&
    lib.startup.adaptor !== null,
  dagre: (lib) => typeof lib.layout === "function" && typeof lib.graphlib?.Graph === "function",
  d3: (lib) => typeof lib.forceSimulation === "function",
};

const GLOBALS = { mathjax: "MathJax", dagre: "dagre", d3: "d3" };

export function librariesFrom(win) {
  const libraries = {};
  for (const [name, check] of Object.entries(MEMBERS)) {
    const lib = win[GLOBALS[name]];
    if (lib == null || !check(lib)) return { error: name };
    libraries[name] = lib;
  }
  return libraries;
}
