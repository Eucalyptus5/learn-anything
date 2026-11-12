const PLACES = {
  about: "About you",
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
