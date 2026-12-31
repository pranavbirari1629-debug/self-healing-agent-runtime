import { Fault, type Job } from "./runtime.ts";

const fmt = (n: number) => {
  if (!Number.isFinite(n))
    throw new Fault(
      "The result must be finite. Check the expression and divisors.",
    );
  return String(Number(n.toPrecision(13)));
};
const wrong = (s: string): never => {
  throw new Fault(s);
};
function calculate(input: string) {
  let text = input
    .toLowerCase()
    .trim()
    .replace(/[?=]$/, "")
    .replace(/[×]/g, "*")
    .replace(/÷/g, "/")
    .replace(/−/g, "-");
  text = text
    .replace(/\b(plus|add)\b/g, "+")
    .replace(/\bminus\b/g, "-")
    .replace(/\b(times|multiplied by|x)\b/g, "*")
    .replace(/\bdivided by\b/g, "/")
    .replace(/\bpercent\b/g, "%")
    .replace(/%\s*of\b/g, "%*")
    .replace(/\*\*/g, "^");
  if (text.length > 500) wrong("Use an expression of at most 500 characters.");
  const tokens = text.match(/\d*\.?\d+(?:e[-+]?\d+)?|[a-z]+|\S/g) ?? [];
  let i = 0;
  function atom(): number {
    const t = tokens[i++];
    if (t === "(") {
      const result = sum();
      if (tokens[i++] !== ")") wrong("Check the parentheses.");
      return result;
    }
    if (t === "pi") return Math.PI;
    if (t === "e") return Math.E;
    if (["sqrt", "abs", "round", "floor", "ceil", "log"].includes(t)) {
      if (tokens[i] !== "(")
        wrong("Put the function input inside parentheses.");
      return Math[t as "sqrt"](atom());
    }
    if (!t || !Number.isFinite(Number(t)))
      wrong("Use numbers, parentheses, +, −, *, /, ^, %, or sqrt().");
    return Number(t);
  }
  function power(): number {
    if (tokens[i] === "-" || tokens[i] === "+")
      return (tokens[i++] === "-" ? -1 : 1) * power();
    let n = atom();
    if (tokens[i] === "%") {
      i++;
      n /= 100;
    }
    if (tokens[i] === "^") {
      i++;
      n = n ** power();
    }
    return n;
  }
  function product() {
    let n = power();
    while (tokens[i] === "*" || tokens[i] === "/")
      n = tokens[i++] === "*" ? n * power() : n / power();
    return n;
  }
  function sum() {
    let n = product();
    while (tokens[i] === "+" || tokens[i] === "-")
      n = tokens[i++] === "+" ? n + product() : n - product();
    return n;
  }
  const value = sum();
  if (i !== tokens.length)
    wrong(
      "I could not parse the entire expression. Check for missing operators.",
    );
  return fmt(value);
}
const units: Record<string, [string, number]> = {
  km: ["length", 1000],
  mi: ["length", 1609.344],
  m: ["length", 1],
  cm: ["length", 0.01],
  mm: ["length", 0.001],
  in: ["length", 0.0254],
  ft: ["length", 0.3048],
  yd: ["length", 0.9144],
  kg: ["mass", 1],
  g: ["mass", 0.001],
  lb: ["mass", 0.45359237],
  oz: ["mass", 0.028349523125],
  mg: ["mass", 0.000001],
  s: ["time", 1],
  min: ["time", 60],
  h: ["time", 3600],
  day: ["time", 86400],
  week: ["time", 604800],
  ms: ["time", 0.001],
  l: ["volume", 1],
  ml: ["volume", 0.001],
  gb: ["data", 1000000000],
  mb: ["data", 1000000],
  kb: ["data", 1000],
  byte: ["data", 1],
  tb: ["data", 1000000000000],
};
function convert(value: number, a: string, b: string) {
  const map: Record<string, string> = {
    kilometer: "km",
    kilometre: "km",
    mile: "mi",
    meter: "m",
    metre: "m",
    inch: "in",
    inche: "in",
    pound: "lb",
    feet: "ft",
    foot: "ft",
    kilogram: "kg",
    gram: "g",
    second: "s",
    minute: "min",
    hour: "h",
    hr: "h",
    celsius: "c",
    fahrenheit: "f",
    kelvin: "k",
    liter: "l",
    litre: "l",
    yard: "yd",
  };
  const unit = (s: string) =>
    map[s] ??
    (Object.hasOwn(units, s)
      ? s
      : (map[s.replace(/s$/, "")] ?? s.replace(/s$/, "")));
  const x = unit(a),
    y = unit(b);
  if ([x, y].every((v) => ["f", "c", "k"].includes(v))) {
    const c =
      x === "f" ? ((value - 32) * 5) / 9 : x === "k" ? value - 273.15 : value;
    if (value < (x === "f" ? -459.67 : x === "k" ? 0 : -273.15))
      wrong("Temperature is below absolute zero.");
    return (
      fmt(
        y === "f"
          ? (c * 9) / 5 + 32
          : y === "k"
            ? x === "f" && value === -459.67
              ? 0
              : c + 273.15
            : c,
      ) +
      " " +
      y.toUpperCase()
    );
  }
  if (
    !Object.hasOwn(units, x) ||
    !Object.hasOwn(units, y) ||
    units[x][0] !== units[y][0]
  )
    wrong(
      "Use compatible length, temperature, weight, time, data or volume units.",
    );
  return fmt((value * units[x][1]) / units[y][1]) + " " + y;
}
function numbers(s: string) {
  const parts = s
    .trim()
    .replace(/^\[|\]$/g, "")
    .split(/[,;\s]+/)
    .filter(Boolean);
  if (!parts.length || !parts.every((v) => Number.isFinite(Number(v))))
    wrong("Give a comma-separated list of numbers after a colon.");
  return parts.map(Number);
}
function stats(nums: number[], which: string) {
  const sorted = nums.slice().sort((a, b) => a - b);
  const n = sorted.length,
    total = nums.reduce((a, b) => a + b, 0),
    mean = total / n;
  const pairs: [string, number][] = [
    ["Count", n],
    ["Sum", total],
    ["Mean", mean],
    [
      "Median",
      (sorted[Math.floor((n - 1) / 2)] + sorted[Math.floor(n / 2)]) / 2,
    ],
    ["Minimum", sorted[0]],
    ["Maximum", sorted[n - 1]],
    ["Range", sorted[n - 1] - sorted[0]],
    [
      "Standard deviation",
      Math.sqrt(nums.reduce((a, b) => a + (b - mean) ** 2, 0) / n),
    ],
  ];
  const wanted = which
    .replace(/average/g, "mean")
    .replace(/\bmin\b/g, "minimum")
    .replace(/\bmax\b/g, "maximum")
    .replace(/total/g, "sum");
  const chosen = pairs.filter(([label]) =>
    new RegExp("\\b" + label.toLowerCase() + "\\b").test(wanted),
  );
  return (chosen.length ? chosen : pairs)
    .map(([k, v]) => k + "  ·  " + fmt(v))
    .join("\n");
}
function rowsOf(s: string) {
  const rows: string[][] = [];
  let row: string[] = [],
    field = "",
    quoted = false,
    closed = false;
  const delimiter = s.split("\n")[0].includes("\t") ? "\t" : ",";
  const text = s.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n") + "\n";
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          quoted = false;
          closed = true;
        }
      } else field += c;
    } else if (c === delimiter || c === "\n") {
      row.push(closed ? field : field.trim());
      field = "";
      closed = false;
      if (c === "\n") {
        if (row.length > 1 || row.some(Boolean)) rows.push(row);
        row = [];
      }
    } else if (c === '"' && !field && !closed) quoted = true;
    else if (closed || c === '"')
      wrong("Check the quotes and separators in this row.");
    else field += c;
  }
  if (
    quoted ||
    rows.length < 2 ||
    rows[0].length > 100 ||
    rows.some((row) => row.length !== rows[0].length)
  )
    wrong("Use CSV with a header and equally sized rows, up to 100 columns.");
  const [head, ...data] = rows;
  if (head.some((k) => !k) || new Set(head).size !== head.length)
    wrong("Each column needs a unique name.");
  return { head, data };
}
function table(input: string, json: boolean) {
  const { head, data } = rowsOf(input);
  if (json) {
    // Reject repeated long headers before expanding a small CSV into a huge object.
    if (data.length * head.reduce((n, col) => n + col.length + 6, 0) > 140000)
      wrong("The output is too large. Shorten the headers or use fewer rows.");
    return JSON.stringify(
      data.map((r) => Object.fromEntries(head.map((h, j) => [h, r[j]]))),
      null,
      2,
    );
  }
  const lines = [data.length + " rows · " + head.length + " columns"];
  for (const [j, h] of head.entries()) {
    const col = data.map((row) => row[j]).filter((s) => s !== "");
    const values = col.map(Number);
    const detail =
      col.length && values.every(Number.isFinite)
        ? stats(values, "sum mean minimum maximum")
        : "Unique values  ·  " + new Set(col).size;
    lines.push(
      h + "   /   " + (data.length - col.length) + " missing\n" + detail,
    );
  }
  return lines.join("\n\n");
}
function words(s: string) {
  return s.match(/[\p{L}\p{M}\p{N}]+(?:['’-][\p{L}\p{M}\p{N}]+)*/gu) ?? [];
}
function language(input: string, keywords: boolean) {
  const common = new Set(
    "for the are can but and this that with from they was our will has have their its into when then than these your there more you his her them about were had".split(
      " ",
    ),
  );
  const counts = new Map<string, number>();
  const terms = (s: string) =>
    words(s.toLowerCase()).filter((t) => t.length > 2 && !common.has(t));
  for (const t of terms(input)) counts.set(t, (counts.get(t) ?? 0) + 1);
  if (keywords)
    return (
      [...counts]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 12)
        .map(([t, c]) => t + "  ·  " + c)
        .join("\n") || "No keywords found."
    );
  const sentences =
    input
      .match(/[^.!?\n]+[.!?]*/g)
      ?.map((s) => s.trim())
      .filter(Boolean) ?? [];
  if (!sentences.length) wrong("Please include text to summarize.");
  const best = sentences
    .map((s, i) => {
      const tokens = terms(s);
      return {
        s,
        i,
        score:
          tokens.reduce((n, t) => n + (counts.get(t) ?? 0), 0) /
          Math.sqrt(1 + tokens.length),
      };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, Math.min(5, Math.ceil(sentences.length / 3)));
  return best
    .sort((a, b) => a.i - b.i)
    .map((x) => "• " + x.s)
    .join("\n");
}
export function builtin(prompt: string, file = "", filename = ""): Job | null {
  const normalized = prompt
    .trim()
    .replace(/^(?:please |can you |could you )+/i, "")
    .replace(/^([^:\n]+)\?$/, "$1")
    .trim();
  const split = normalized.search(/[:\n]/);
  const command = (file || split < 0 ? normalized : normalized.slice(0, split))
    .trim()
    .toLowerCase();
  if (
    /^(write|build|create|explain|translate|describe how|draft|generate|send|open|make|teach|compare|why)\b/.test(
      command,
    )
  )
    return null;
  const input = file || (split < 0 ? "" : normalized.slice(split + 1)).trim();
  const simple = (
    name: string,
    fn: () => string,
    verify?: (v: string) => boolean,
    check?: string,
  ): Job => ({
    name,
    run: fn,
    verify,
    check: check ?? (verify ? "The numeric output must be finite." : undefined),
    idempotent: true,
  });
  const requireInput = () =>
    input || wrong("Attach a file or paste the input after a colon.");
  if (
    /^(analy[sz]e|inspect|summari[sz]e) (?:the |this |attached )?logs?\b/.test(
      command,
    ) ||
    (/\.log$/i.test(filename) && /^analy[sz]e\b/.test(command))
  ) {
    return simple("Log analysis", () => {
      const lines = requireInput().split(/\r\n?|\n/);
      let nonempty = 0;
      const bucket = new Map<string, number>();
      const issues = [];
      for (const [i, s] of lines.entries()) {
        if (!s.trim()) continue;
        nonempty++;
        const level =
          s
            .match(
              /\b(fatal|critical|error|warn(?:ing)?|info|debug|trace)\b/i,
            )?.[0]
            .toUpperCase()
            .replace("WARNING", "WARN") ?? "OTHER";
        bucket.set(level, (bucket.get(level) ?? 0) + 1);
        if (issues.length < 5 && /^(FATAL|CRITICAL|ERROR|WARN)$/.test(level))
          issues.push(i + 1 + "   " + s.slice(0, 220));
      }
      return [
        nonempty + " nonempty lines",
        ...Array.from(bucket, ([level, n]) => level + "  ·  " + n),
        ...(issues.length ? ["", "First warnings and errors", ...issues] : []),
      ].join("\n");
    });
  }
  const conversion = normalized
    .toLowerCase()
    .match(
      /^(?:convert\s+|what is\s+)?(-?\d+(?:\.\d+)?)\s*°?([a-z]+)\s+(?:in|into|to)\s+°?([a-z]+)$/,
    );
  if (!file && conversion)
    return simple(
      "Unit conversion",
      () => convert(+conversion[1], conversion[2], conversion[3]),
      (s) => Number.isFinite(parseFloat(s)),
    );
  if (
    (/\bcsv\b|\btsv\b/.test(command) &&
      /analy[sz]|describe|summary|stats|to json|into json/.test(command)) ||
    (/\.(csv|tsv)$/i.test(filename) &&
      /analy[sz]e|describe|summary|to json|into json/.test(command))
  ) {
    const json = /to json|into json/.test(command);
    return simple(
      json ? "CSV to JSON" : "Table analysis",
      () => table(requireInput(), json),
      json
        ? (s) => {
            const rows = JSON.parse(s);
            const { data, head } = rowsOf(input);
            return (
              rows.length === data.length &&
              data.every((row, i) =>
                row.every((v, j) => rows[i][head[j]] === v),
              )
            );
          }
        : (s) => {
            const { head, data } = rowsOf(input);
            return (
              s.startsWith(
                data.length + " rows · " + head.length + " columns\n",
              ) && head.every((h) => s.includes("\n" + h + "   /   "))
            );
          },
      json
        ? "Each field must match its source column and row."
        : "The reported dimensions and column names must match the source table.",
    );
  }
  if (
    /\bjson\b/.test(command) &&
    /format|pretty|validate|minify|indent|clean/.test(command)
  ) {
    return simple(
      "JSON formatter",
      () => {
        const text = requireInput();
        try {
          const value = JSON.parse(text, (_, v) => {
            if (
              typeof v === "number" &&
              (!Number.isFinite(v) ||
                (Number.isInteger(v) && !Number.isSafeInteger(v)))
            )
              throw new Fault(
                "Use strings for large integers or non-finite values.",
              );
            return v;
          });
          return JSON.stringify(
            value,
            null,
            command.includes("minify") ? 0 : 2,
          );
        } catch (e) {
          if (e instanceof Fault) throw e;
          throw new Fault(
            "Invalid JSON. Check double quotes, commas and brackets.",
          );
        }
      },
      (s) =>
        JSON.stringify(JSON.parse(s)) === JSON.stringify(JSON.parse(input)),
      "The formatted value must match the parsed input.",
    );
  }
  if (/^(summari[sz]e|summary|extract key points|tldr)\b/.test(command))
    return input
      ? simple("Extractive summary", () => language(input, false))
      : null;
  if (/\bkeywords?\b/.test(command) && input)
    return simple("Keyword frequency", () => language(input, true));
  if (
    /\b(count|word count|how many)\b/.test(command) &&
    /\b(words?|lines?|characters?|sentences?)\b/.test(command) &&
    input
  ) {
    return simple("Text statistics", () =>
      [
        words(input).length + " words",
        Array.from(input).length + " characters",
        input.split(/\r?\n/).length + " lines",
        (input.match(/[^.!?\n]+[.!?]*/g) ?? []).filter((v) => v.trim()).length +
          " sentences",
      ].join("\n"),
    );
  }
  if (
    /\b(extract|find|list)\b/.test(command) &&
    /\b(emails?|links?|urls?)\b/.test(command) &&
    input
  ) {
    const email = command.includes("email");
    return simple(
      email ? "Extract emails" : "Extract URLs",
      () =>
        [
          ...new Set(
            input
              .split(/\s+/)
              .flatMap(
                (chunk) =>
                  chunk
                    .slice(0, 2048)
                    .match(
                      email
                        ? /[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}/g
                        : /https?:\/\/[^\s<>"]+/gi,
                    ) ?? [],
              ),
          ),
        ].join("\n") || "No matches found.",
    );
  }
  if (
    /\b(sort|deduplicate|dedupe|unique|remove duplicates|alphabetize|reverse|uppercase|lowercase|upper case|lower case|title case)\b/.test(
      command,
    ) &&
    input
  ) {
    return simple("Text transformation", () => {
      const separate = input.includes("\n") ? "\n" : ",";
      let arr = input
        .split(separate)
        .map((v) => v.trim())
        .filter(Boolean);
      if (/dedup|duplicates|unique/.test(command)) arr = [...new Set(arr)];
      if (
        /sort|alphabetize/.test(command) &&
        arr.every((v) => Number.isFinite(Number(v)))
      )
        arr.sort((a, b) => Number(a) - Number(b));
      else if (/sort|alphabetize/.test(command))
        arr.sort(new Intl.Collator("en", { numeric: true }).compare);
      if (/reverse|descending/.test(command)) arr.reverse();
      let text = arr.join(separate === "," ? ", " : "\n");
      if (/upper/.test(command)) text = text.toUpperCase();
      if (/lower/.test(command)) text = text.toLowerCase();
      if (/title case/.test(command))
        text = text.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
      return text || wrong("No values to transform.");
    });
  }
  if (
    /\b(mean|median|sum|average|statistics|stats|analyze|analyse|minimum|maximum|standard deviation|range|total)\b/.test(
      command,
    )
  ) {
    const data =
      input ||
      normalized.replace(
        /^(?:find |calculate |compute |what is |the |of |and |average |mean |median |sum |total |statistics |stats |range |minimum |maximum |standard deviation |analy[sz]e |these |numbers )+/i,
        "",
      );
    if (
      data &&
      (command === "analyze numbers" || /^[\[\]\d.,;\s+eE-]+$/.test(data))
    )
      return simple(
        "Number analysis",
        () => stats(numbers(data), command),
        (s) =>
          s.split("\n").every((l) => Number.isFinite(Number(l.split("·")[1]))),
      );
  }
  const natural = normalized
    .toLowerCase()
    .match(
      /^(add|subtract|multiply|divide) (-?\d+(?:\.\d+)?) (and|from|by|to) (-?\d+(?:\.\d+)?)$/,
    );
  if (!file && natural) {
    const [, op, a, link, b] = natural;
    const expr =
      op === "add"
        ? a + "+" + b
        : op === "multiply"
          ? a + "*" + b
          : op === "divide"
            ? a + "/" + b
            : link === "from"
              ? b + "-" + a
              : a + "-" + b;
    return simple(
      "Calculator",
      () => calculate(expr),
      (s) => Number.isFinite(Number(s)),
    );
  }
  const exp = normalized
    .replace(/(\d),(?=\d{3}(?:\D|$))/g, "$1")
    .replace(
      /^(?:calculate|evaluate|solve|compute|what(?:'s| is))\s*:?\s*/i,
      "",
    );
  if (
    !file &&
    (/^[\d.(+\-]/.test(exp) ||
      /^(sqrt|abs|round|floor|ceil|log|pi)\b/i.test(exp)) &&
    !/[a-z]{2,}/i.test(
      exp.replace(
        /plus|minus|percent|multiplied by|divided by|times|of|sqrt|abs|round|floor|ceil|log|pi/gi,
        "",
      ),
    )
  )
    return simple(
      "Calculator",
      () => calculate(exp),
      (s) => Number.isFinite(Number(s)),
    );
  return null;
}
