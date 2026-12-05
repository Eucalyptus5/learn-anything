const PLACES = {
  about: "About you",
  story: "The story",
  check: "Quick check",
  predict: "Your prediction",
  picture: "First picture",
};
const QUESTIONS = 5;

export function whereLine(stage, filled, rows, current) {
  const at = rows.findIndex((row) => row.id === current);
  if (at !== -1) return { place: rows[at].title, count: `${at + 1} of ${rows.length}` };
  if (stage === null) return { place: "Getting started", count: "" };
  const asked = Math.min(filled + 1, QUESTIONS);
  return {
    place: PLACES[stage],
    count: stage === "check" ? `question ${asked} of ${QUESTIONS}` : "",
  };
}

function bare(text) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
}

export function holdsSentence(question, sentence) {
  const run = bare(sentence);
  return run !== "" && bare(question).includes(run);
}

export function justTold(before, after, marked) {
  const added = after.filter((fact) => !before.includes(fact));
  return added.length > 0 ? added : marked.filter((fact) => after.includes(fact));
}

export function atFoot(scrollTop, clientHeight, scrollHeight) {
  return scrollHeight - scrollTop - clientHeight <= 24;
}

export function partGroups(parts) {
  const groups = [];
  for (const part of parts) {
    const open = groups.at(-1);
    if (open !== undefined && open.group === part.group) open.parts.push(part);
    else groups.push({ group: part.group, parts: [part] });
  }
  return groups;
}
