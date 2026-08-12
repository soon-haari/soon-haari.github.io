const MINUTE_MS = 60_000;
const KST_OFFSET_MS = 9 * 60 * MINUTE_MS;
const SHA256_HEX = /^[0-9a-f]{64}$/;

export const DEFAULT_THRESHOLDS = Object.freeze({
  aMinutes: 10,
  bMinutes: 2,
  cMinutes: 4,
});

export const WHITELIST_WINDOWS = Object.freeze([
  {
    name: "Challenge access recovery notice",
    start: Date.parse("2026-08-08T11:24:00+09:00"),
    end: Date.parse("2026-08-08T11:38:59.999+09:00"),
  },
  {
    name: "Challenge response-delay notice",
    start: Date.parse("2026-08-08T13:31:00+09:00"),
    end: Date.parse("2026-08-08T13:41:59.999+09:00"),
  },
  {
    name: "Dynamic Container fix and automatic rejudging",
    start: Date.parse("2026-08-08T14:23:00+09:00"),
    end: Date.parse("2026-08-08T14:41:59.999+09:00"),
  },
]);

export function parseTimestamp(value) {
  if (typeof value !== "string" || !/(?:Z|[+-]\d{2}:\d{2})$/.test(value)) {
    throw new Error("solved_at_kst must include timezone information.");
  }

  const timestamp = Date.parse(value);
  if (!Number.isFinite(timestamp)) {
    throw new Error(`Invalid solved_at_kst value: ${value}`);
  }
  return timestamp;
}

function matchingWhitelist(solves) {
  const timestamps = solves.map((solve) => solve.timestamp);
  const first = Math.min(...timestamps);
  const last = Math.max(...timestamps);
  const window = WHITELIST_WINDOWS.find(
    (candidate) => candidate.start <= first && last <= candidate.end,
  );
  return window?.name ?? null;
}

function loadMemberSolves(team) {
  const solvesByMember = new Map();
  const rawSolves = team.solves ?? [];
  if (!Array.isArray(rawSolves)) {
    throw new Error("A team's solves must be an array.");
  }

  for (const rawSolve of rawSolves) {
    const solverHash = rawSolve.solver_name;
    if (typeof solverHash !== "string" || !SHA256_HEX.test(solverHash)) {
      throw new Error(
        "A team contains a solver_name that is not masked as a SHA-256 digest.",
      );
    }

    if (!solvesByMember.has(solverHash)) {
      solvesByMember.set(solverHash, []);
    }
    solvesByMember.get(solverHash).push({
      challengeName: rawSolve.challenge_name,
      timestamp: parseTimestamp(rawSolve.solved_at_kst),
    });
  }

  for (const solves of solvesByMember.values()) {
    solves.sort((left, right) => left.timestamp - right.timestamp);
  }
  return solvesByMember;
}

function buildPairs(solves) {
  const pairs = [];
  for (let index = 0; index + 1 < solves.length; index += 1) {
    const first = solves[index];
    const second = solves[index + 1];
    const sequence = [first, second];
    pairs.push({
      first,
      second,
      elapsedMs: second.timestamp - first.timestamp,
      whitelistName: matchingWhitelist(sequence),
    });
  }
  return pairs;
}

function buildTriples(solves) {
  const triples = [];
  for (let index = 0; index + 2 < solves.length; index += 1) {
    const first = solves[index];
    const second = solves[index + 1];
    const third = solves[index + 2];
    const sequence = [first, second, third];
    triples.push({
      first,
      second,
      third,
      elapsedMs: third.timestamp - first.timestamp,
      whitelistName: matchingWhitelist(sequence),
    });
  }
  return triples;
}

function shortest(items) {
  return items.reduce(
    (best, item) => (best === null || item.elapsedMs < best.elapsedMs ? item : best),
    null,
  );
}

function formatMinutes(value) {
  return String(Number(value));
}

function formatTimestamp(timestamp) {
  const kst = new Date(timestamp + KST_OFFSET_MS);
  const pad = (value) => String(value).padStart(2, "0");
  return `${pad(kst.getUTCHours())}:${pad(kst.getUTCMinutes())}:${pad(kst.getUTCSeconds())}`;
}

function formatDuration(elapsedMs) {
  const totalSeconds = Math.floor(elapsedMs / 1000);
  if (totalSeconds < 60) {
    return `${totalSeconds} ${totalSeconds === 1 ? "second" : "seconds"}`;
  }
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds - minutes * 60;
  return (
    `${minutes} ${minutes === 1 ? "minute" : "minutes"} ` +
    `${seconds} ${seconds === 1 ? "second" : "seconds"}`
  );
}

function formatCompactDuration(elapsedMs) {
  const totalSeconds = Math.floor(elapsedMs / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds - minutes * 60;
  return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`;
}

function formatSolve(solve, includeChallengeName = true) {
  const timestamp = formatTimestamp(solve.timestamp);
  return includeChallengeName ? `${solve.challengeName}(${timestamp})` : timestamp;
}

function tripleReason(
  triple,
  aMinutes,
  includeChallengeName = true,
  includeThreshold = true,
) {
  const reason =
    `Criterion 1: ${formatSolve(triple.first, includeChallengeName)} → ` +
    `${formatSolve(triple.second, includeChallengeName)} → ` +
    `${formatSolve(triple.third, includeChallengeName)}, ` +
    `total span ${formatDuration(triple.elapsedMs)}`;
  return includeThreshold
    ? `${reason} (threshold: no more than ${formatMinutes(aMinutes)} minutes)`
    : reason;
}

function pairReason(
  pair,
  bMinutes,
  includeChallengeName = true,
  includeThreshold = true,
) {
  const reason =
    `Criterion 2: ${formatSolve(pair.first, includeChallengeName)} → ` +
    `${formatSolve(pair.second, includeChallengeName)}, ` +
    `interval ${formatDuration(pair.elapsedMs)}`;
  return includeThreshold
    ? `${reason} (threshold: no more than ${formatMinutes(bMinutes)} minutes)`
    : reason;
}

function repeatedPairsReason(pairs, cMinutes, includeChallengeName = true) {
  const examples = pairs
    .slice(0, 2)
    .map(
      (pair) =>
        `${formatSolve(pair.first, includeChallengeName)} → ` +
        `${formatSolve(pair.second, includeChallengeName)} ` +
        `[${formatDuration(pair.elapsedMs)}]`,
    )
    .join("; ");
  return (
    `Criterion 3: ${pairs.length} solve intervals were no more than ` +
    `${formatMinutes(cMinutes)} minutes each (non-adjacent intervals ` +
    `are allowed). Examples: ${examples}`
  );
}

function tripleDisplayReason(triple) {
  return (
    `Criterion 1: ${formatSolve(triple.first, false)} → ` +
    `${formatSolve(triple.second, false)} → ` +
    `${formatSolve(triple.third, false)}, ` +
    formatCompactDuration(triple.elapsedMs)
  );
}

function pairDisplayReason(pair) {
  return (
    `Criterion 2: ${formatSolve(pair.first, false)} → ` +
    `${formatSolve(pair.second, false)}, ` +
    formatCompactDuration(pair.elapsedMs)
  );
}

function repeatedPairsDisplayReason(pairs) {
  const examples = pairs
    .slice(0, 2)
    .map(
      (pair) =>
        `${formatSolve(pair.first, false)} → ` +
        `${formatSolve(pair.second, false)} ` +
        `(${formatCompactDuration(pair.elapsedMs)})`,
    )
    .join(", ");
  return `Criterion 3: ${examples}`;
}

export function analyzeMember(solverHash, solves, thresholds = DEFAULT_THRESHOLDS) {
  const { aMinutes, bMinutes, cMinutes } = thresholds;
  const pairs = buildPairs(solves);
  const triples = buildTriples(solves);

  const rawA = triples.filter((triple) => triple.elapsedMs <= aMinutes * MINUTE_MS);
  const rawB = pairs.filter((pair) => pair.elapsedMs <= bMinutes * MINUTE_MS);
  const rawC = pairs.filter((pair) => pair.elapsedMs <= cMinutes * MINUTE_MS);

  const eligibleA = rawA.filter((triple) => triple.whitelistName === null);
  const eligibleB = rawB.filter((pair) => pair.whitelistName === null);
  const eligibleC = rawC.filter((pair) => pair.whitelistName === null);

  const reasons = [];
  const displayReasons = [];
  const evidenceTimes = [];

  if (eligibleA.length > 0) {
    const strongestA = shortest(eligibleA);
    reasons.push(tripleReason(strongestA, aMinutes));
    displayReasons.push(tripleDisplayReason(strongestA));
    evidenceTimes.push(strongestA.first.timestamp);
  }

  if (eligibleB.length > 0) {
    const strongestB = shortest(eligibleB);
    reasons.push(pairReason(strongestB, bMinutes));
    displayReasons.push(pairDisplayReason(strongestB));
    evidenceTimes.push(strongestB.first.timestamp);
  }

  if (eligibleC.length >= 2) {
    const chronologicalC = [...eligibleC].sort(
      (left, right) => left.first.timestamp - right.first.timestamp,
    );
    reasons.push(repeatedPairsReason(chronologicalC, cMinutes));
    displayReasons.push(repeatedPairsDisplayReason(chronologicalC));
    evidenceTimes.push(chronologicalC[0].first.timestamp);
  }

  const rawRuleMatch = rawA.length > 0 || rawB.length > 0 || rawC.length >= 2;
  if (reasons.length === 0 && !rawRuleMatch) {
    return null;
  }

  const allRaw = [...rawA, ...rawB, ...rawC];
  const whitelistNames = [
    ...new Set(
      allRaw.map((item) => item.whitelistName).filter((name) => name !== null),
    ),
  ].sort();

  if (reasons.length > 0) {
    return {
      solverHash,
      reasons,
      displayReasons,
      firstEvidenceTime: Math.min(...evidenceTimes),
      whitelistedOnly: false,
      whitelistNames,
    };
  }

  return {
    solverHash,
    reasons: [],
    displayReasons: [],
    firstEvidenceTime: Math.min(...allRaw.map((item) => item.first.timestamp)),
    whitelistedOnly: true,
    whitelistNames,
  };
}

export function analyzeTeam(team, thresholds = DEFAULT_THRESHOLDS) {
  const results = [];
  for (const [solverHash, solves] of loadMemberSolves(team)) {
    const result = analyzeMember(solverHash, solves, thresholds);
    if (result !== null) {
      results.push(result);
    }
  }
  return results.sort(
    (left, right) => left.firstEvidenceTime - right.firstEvidenceTime,
  );
}

function validateThresholds(thresholds) {
  for (const [name, value] of Object.entries(thresholds)) {
    if (!Number.isFinite(value) || value <= 0) {
      throw new Error(`${name} must be numeric and greater than zero.`);
    }
  }
}

function buildReportData(teams, thresholds) {
  if (!Array.isArray(teams)) {
    throw new Error("The top-level JSON value must be an array of teams.");
  }
  validateThresholds(thresholds);

  const orderedTeams = [...teams];

  const entries = [];
  let suspiciousTeamCount = 0;
  let suspiciousMemberCount = 0;

  for (const team of orderedTeams) {
    const analyses = analyzeTeam(team, thresholds);
    const suspicious = analyses.filter((result) => !result.whitelistedOnly);
    const whitelisted = analyses.filter((result) => result.whitelistedOnly);
    if (suspicious.length > 0) {
      suspiciousTeamCount += 1;
      suspiciousMemberCount += suspicious.length;
    }
    entries.push({ team, suspicious, whitelisted });
  }

  return {
    entries,
    totalTeamCount: orderedTeams.length,
    suspiciousTeamCount,
    suspiciousMemberCount,
  };
}

function criteriaLine(thresholds) {
  return (
    `Detection criteria (OR): A=${formatMinutes(thresholds.aMinutes)} minutes, ` +
    `B=${formatMinutes(thresholds.bMinutes)} minutes, ` +
    `C=${formatMinutes(thresholds.cMinutes)} minutes at least twice`
  );
}

export function renderReport(
  teams,
  thresholds = DEFAULT_THRESHOLDS,
  showWhitelisted = false,
) {
  const report = buildReportData(teams, thresholds);
  const lines = [
    `${report.suspiciousTeamCount} of ${report.totalTeamCount} teams were ` +
      "flagged as suspicious.",
    "These logs were analyzed against the top 50 teams as of 17:12 " +
      "(48 minutes before the contest ended).",
    criteriaLine(thresholds),
    "",
  ];

  for (const { suspicious, whitelisted } of report.entries) {
    if (suspicious.length > 0) {
      lines.push("Suspicious team.");
      lines.push(
        `Reason: ${suspicious.length} member(s) met at least one of the OR criteria.`,
      );
      for (const result of suspicious) {
        lines.push(`  Member "${result.solverHash}" is suspected of cheating.`);
        lines.push(`  Reason: ${result.reasons.join("; ")}`);
      }
      lines.push("");
    }

    for (const result of whitelisted) {
      if (showWhitelisted) {
        lines.push(
          `[Whitelisted: ${result.whitelistNames.join(", ")}] Member ` +
            `"${result.solverHash}" was excluded.`,
        );
      }
    }
  }

  return `${lines.join("\n")}\n`;
}

export function renderMarkdownReport(
  teams,
  thresholds = DEFAULT_THRESHOLDS,
) {
  const report = buildReportData(teams, thresholds);
  const lines = [
    `**${report.suspiciousTeamCount} of ${report.totalTeamCount} teams were ` +
      "flagged as suspicious.**",
    "",
    "> These logs were analyzed against the top 50 teams as of 17:12 " +
      "(48 minutes before the contest ended).",
    "",
    "---",
    "",
  ];
  let renderedTeam = false;

  for (const { suspicious } of report.entries) {
    if (suspicious.length > 0) {
      if (renderedTeam) {
        lines.push("---", "");
      }
      for (const result of suspicious) {
        lines.push(`**Member:** \`${result.solverHash}\``);
        for (const reason of result.displayReasons) {
          lines.push(`- ${reason}`);
        }
        lines.push("");
      }
      renderedTeam = true;
    }

  }
  return `${lines.join("\n")}\n`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderInlineMarkdown(value) {
  const codeSpans = [];
  const tokenized = String(value).replace(/`([^`]*)`/g, (_match, code) => {
    const token = `\u0000CODE${codeSpans.length}\u0000`;
    codeSpans.push(code);
    return token;
  });
  let html = escapeHtml(tokenized).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  codeSpans.forEach((code, index) => {
    const codeHtml = SHA256_HEX.test(code)
      ? `<button type="button" class="hacksium-hash" ` +
        `data-copy-hash="${code}" ` +
        `title="${code} — click to copy" ` +
        `aria-label="Copy full SHA-256 hash ${code}">` +
        `${code.slice(0, 6)}...</button>`
      : `<code>${escapeHtml(code)}</code>`;
    html = html.replace(`\u0000CODE${index}\u0000`, codeHtml);
  });
  return html;
}

async function copyText(value) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(value);
    return;
  }

  let copyEventHandled = false;
  const handleCopy = (event) => {
    if (event.clipboardData === null) {
      return;
    }
    event.clipboardData.setData("text/plain", value);
    event.preventDefault();
    copyEventHandled = true;
  };
  const textarea = document.createElement("textarea");
  textarea.value = value;
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.append(textarea);
  textarea.select();
  document.addEventListener("copy", handleCopy);
  const copied = document.execCommand("copy");
  document.removeEventListener("copy", handleCopy);
  textarea.remove();
  if (copied && copyEventHandled) {
    return;
  }

  throw new Error("Could not copy the hash.");
}

export function markdownToHtml(markdown) {
  const html = [];
  let listOpen = false;
  const closeList = () => {
    if (listOpen) {
      html.push("</ul>");
      listOpen = false;
    }
  };

  for (const rawLine of String(markdown).split("\n")) {
    if (rawLine.startsWith("- ")) {
      if (!listOpen) {
        html.push("<ul>");
        listOpen = true;
      }
      html.push(`<li>${renderInlineMarkdown(rawLine.slice(2))}</li>`);
      continue;
    }

    closeList();
    if (rawLine === "" || /^\s+$/.test(rawLine)) {
      continue;
    }
    if (rawLine === "---") {
      html.push("<hr>");
    } else if (rawLine.startsWith("### ")) {
      html.push(`<h3>${renderInlineMarkdown(rawLine.slice(4))}</h3>`);
    } else if (rawLine.startsWith("> ")) {
      html.push(`<blockquote><p>${renderInlineMarkdown(rawLine.slice(2))}</p></blockquote>`);
    } else {
      html.push(`<p>${renderInlineMarkdown(rawLine)}</p>`);
    }
  }
  closeList();
  return html.join("");
}

export async function mountHacksiumFilter(root) {
  const form = root.querySelector("form");
  const status = root.querySelector("[data-filter-status]");
  const output = root.querySelector("[data-filter-output]");
  const runButton = form.querySelector('button[type="submit"]');
  const response = await fetch(root.dataset.source);

  if (!response.ok) {
    throw new Error(`Could not load the logs (${response.status}).`);
  }
  const teams = await response.json();
  if (!Array.isArray(teams)) {
    throw new Error("The top-level JSON value must be an array of teams.");
  }

  const run = () => {
    const data = new FormData(form);
    const thresholds = {
      aMinutes: Number(data.get("a")),
      bMinutes: Number(data.get("b")),
      cMinutes: Number(data.get("c")),
    };
    const markdown = renderMarkdownReport(teams, thresholds);
    output.innerHTML = markdownToHtml(markdown);
    output.hidden = false;
    status.hidden = false;
    status.textContent =
      `${teams.length} teams · A=${formatMinutes(thresholds.aMinutes)}m · ` +
      `B=${formatMinutes(thresholds.bMinutes)}m · ` +
      `C=${formatMinutes(thresholds.cMinutes)}m`;
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    try {
      run();
    } catch (error) {
      status.hidden = false;
      status.textContent = "error";
      output.textContent = error instanceof Error ? error.message : String(error);
      output.hidden = false;
    }
  });

  output.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-copy-hash]");
    if (!(button instanceof HTMLButtonElement) || !output.contains(button)) {
      return;
    }

    const shortHash = button.textContent;
    try {
      await copyText(button.dataset.copyHash);
      button.textContent = "copied";
      window.setTimeout(() => {
        if (button.isConnected) {
          button.textContent = shortHash;
        }
      }, 1000);
    } catch (error) {
      status.hidden = false;
      status.textContent = error instanceof Error ? error.message : String(error);
    }
  });

  runButton.disabled = false;
}

if (typeof document !== "undefined") {
  for (const root of document.querySelectorAll("[data-hacksium-filter]")) {
    const status = root.querySelector("[data-filter-status]");
    const output = root.querySelector("[data-filter-output]");
    mountHacksiumFilter(root).catch((error) => {
      status.hidden = false;
      status.textContent = "error";
      output.textContent = error instanceof Error ? error.message : String(error);
      output.hidden = false;
    });
  }
}
