const LRU_CACHE_KEY = "neuralsql_lru_cache_v1";
const MAX_CACHE_ENTRIES = 200;

const COMPLEX_DISQUALIFIERS = [
  /\beach\b/i,
  /\bper\b/i,
  /\bevery\b/i,
  /\bgroup\b/i,
  /\bhaving\b/i,
  /\bjoin\b/i,
  /\bnever\b/i,
  /\bwithout\b/i,
  /\bbetween\b/i,
  /\babove\b/i,
  /\bbelow\b/i,
  /\bgreater\b/i,
  /\bless\b/i,
  /\bmore\s+than\b/i,
  /\bfewer\b/i,
  /\bthan\b/i,
  /\bwho\b/i,
  /\bwhose\b/i,
  /\bnot\b/i,
  /\bexcept\b/i,
  /\bunion\b/i,
  /\bintersect\b/i,
  /\bdistinct\b/i,
  /\bnull\b/i,
  /\blike\b/i,
  /\bcontains?\b/i,
  /\bstarts?\b/i,
  /\band\b/i,
  /\bor\b/i,
  /\bwhere\b/i,
  /\bwith\b/i,
  /\bfrom\b/i,
  /\bwhen\b/i,
  /\bif\b/i,
  /\bactive\b/i,
  /\binactive\b/i,
  /\bcancelled\b/i,
  /\bcanceled\b/i,
  /\bcompleted\b/i,
  /\bunresolved\b/i,
  /\bresolved\b/i,
  /\bpending\b/i,
  /\bfailed\b/i,
  /\bfemale\b/i,
  /\bmale\b/i,
  /\bin\s+\d{4}\b/i,
  /[><]/,
];

function quoteIdent(name) {
  return '"' + String(name).replace(/"/g, '""') + '"';
}

function formatSqlString(val) {
  return `'${String(val).replace(/'/g, "''")}'`;
}

export function normalizeQuestion(question) {
  return String(question || "")
    .trim()
    .toLowerCase()
    .replace(/[?!.,;]+$/g, "")
    .replace(/\s+/g, " ");
}

function readLruStore() {
  try {
    const raw = localStorage.getItem(LRU_CACHE_KEY);
    if (!raw) return { order: [], map: {} };
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed?.order) || typeof parsed?.map !== "object" || !parsed.map) {
      return { order: [], map: {} };
    }
    return parsed;
  } catch {
    return { order: [], map: {} };
  }
}

function writeLruStore(store) {
  try {
    localStorage.setItem(LRU_CACHE_KEY, JSON.stringify(store));
  } catch {
  }
}

function cacheKey(dbId, question, engineMode = "auto") {
  return `${dbId}:${engineMode}:${normalizeQuestion(question)}`;
}

export function getCachedSql(dbId, question, engineMode = "auto") {
  const key = cacheKey(dbId, question, engineMode);
  const store = readLruStore();
  if (!(key in store.map)) return null;
  store.order = store.order.filter((k) => k !== key);
  store.order.push(key);
  writeLruStore(store);
  return store.map[key];
}

export function setCachedSql(dbId, question, sql, engineMode = "auto") {
  if (!sql) return;
  const key = cacheKey(dbId, question, engineMode);
  const store = readLruStore();
  store.order = store.order.filter((k) => k !== key);
  store.order.push(key);
  store.map[key] = sql;
  while (store.order.length > MAX_CACHE_ENTRIES) {
    const oldest = store.order.shift();
    if (oldest) delete store.map[oldest];
  }
  writeLruStore(store);
}

export function clearCacheForDb(dbId) {
  const prefix = `${dbId}:`;
  const store = readLruStore();
  store.order = store.order.filter((k) => !k.startsWith(prefix));
  for (const k of Object.keys(store.map)) {
    if (k.startsWith(prefix)) delete store.map[k];
  }
  writeLruStore(store);
}

export function matchStarterSql(schemaEntry, question) {
  if (!schemaEntry || !Array.isArray(schemaEntry.starter_questions)) return null;
  const target = normalizeQuestion(question);
  for (const item of schemaEntry.starter_questions) {
    if (normalizeQuestion(item.question) === target) {
      return item.sql;
    }
  }
  return null;
}

function findMentionedTables(normQ, tablesObj) {
  const exactMatched = [];
  const singularMatched = [];
  const tokens = new Set(normQ.split(/[^a-z0-9_]+/).filter(Boolean));
  for (const tName of Object.keys(tablesObj || {})) {
    const low = tName.toLowerCase();
    const singular = low.endsWith("ies")
      ? `${low.slice(0, -3)}y`
      : low.endsWith("s")
      ? low.slice(0, -1)
      : low;
    if (tokens.has(low) || normQ.includes(low.replace(/_/g, " "))) {
      exactMatched.push(tName);
    } else if (tokens.has(singular)) {
      singularMatched.push(tName);
    }
  }
  if (exactMatched.length > 0) {
    const filteredSingular = singularMatched.filter((sTbl) => {
      const sSing = sTbl.toLowerCase().endsWith("ies")
        ? `${sTbl.toLowerCase().slice(0, -3)}y`
        : sTbl.toLowerCase().replace(/s$/, "");
      return !exactMatched.some((eTbl) =>
        (tablesObj[eTbl]?.columns || []).some(([cName]) => cName.toLowerCase() === sSing)
      );
    });
    return [...exactMatched, ...filteredSingular];
  }
  return singularMatched;
}

function findBestColumnMatch(normQ, tableInfo) {
  const cols = tableInfo?.columns || [];
  const tokens = new Set(normQ.split(/[^a-z0-9_]+/).filter(Boolean));
  let best = null;
  for (const [colName] of cols) {
    const cLow = colName.toLowerCase();
    const spaced = cLow.replace(/_/g, " ");
    if (tokens.has(cLow) || normQ.includes(spaced)) {
      if (!best || colName.length > best.length) {
        best = colName;
      }
    }
  }
  return best;
}

function matchScalarAggregate(normQ, tbl, tblInfo) {
  let aggFn = null;
  if (/\b(?:average|avg|mean)\b/.test(normQ)) aggFn = "AVG";
  else if (/\b(?:sum|combined|total)\b/.test(normQ)) aggFn = "SUM";
  else if (/\b(?:minimum|min|lowest|smallest|earliest|youngest|quickest)\b/.test(normQ)) aggFn = "MIN";
  else if (/\b(?:maximum|max|highest|largest|biggest|latest|oldest)\b/.test(normQ)) aggFn = "MAX";

  if (!aggFn) return null;
  if (/\b(?:top|limit|first|order\s+by|sort)\b/.test(normQ)) return null;

  const col = findBestColumnMatch(normQ, tblInfo);
  if (!col) return null;
  const alias = `${aggFn.toLowerCase()}_${col.toLowerCase()}`;
  return `SELECT ${aggFn}(${quoteIdent(col)}) AS ${quoteIdent(alias)} FROM ${quoteIdent(tbl)}`;
}

function matchSingleEqualityFilter(rawQuestion, normQ, tbl, tblInfo) {
  const eqMatch = rawQuestion.match(/\b(?:where|with)\s+([a-zA-Z0-9_ ]+?)\s*(?:=|is|equals)\s*(?:'([^']+)'|"([^"]+)"|([a-zA-Z0-9_.-]+))\s*[?!.]*$/i);
  if (!eqMatch) return null;

  const colPhrase = eqMatch[1].trim().toLowerCase().replace(/\s+/g, "_");
  const cols = tblInfo?.columns || [];
  const matchedCol = cols.find(([c]) => c.toLowerCase() === colPhrase || c.toLowerCase().replace(/_/g, "") === colPhrase.replace(/_/g, ""));
  if (!matchedCol) return null;

  const rawVal = eqMatch[2] ?? eqMatch[3] ?? eqMatch[4];
  if (rawVal === undefined || rawVal === "") return null;

  const colType = String(matchedCol[1] || "").toUpperCase();
  const isNumericType = colType.includes("INT") || colType.includes("DEC") || colType.includes("FLOAT") || colType.includes("REAL");
  const literal = isNumericType && /^-?\d+(\.\d+)?$/.test(rawVal)
    ? rawVal
    : formatSqlString(rawVal);

  const limMatch = normQ.match(/\blimit\s+(\d+)\b/);
  const limClause = limMatch ? ` LIMIT ${Math.min(200, Math.max(1, parseInt(limMatch[1], 10)))}` : "";
  return `SELECT * FROM ${quoteIdent(tbl)} WHERE ${quoteIdent(matchedCol[0])} = ${literal}${limClause}`;
}

export function matchFastPathSql(schemaEntry, question) {
  if (!schemaEntry || !schemaEntry.tables) return null;
  const rawQ = String(question || "").trim();
  const norm = normalizeQuestion(rawQ);
  if (!norm) return null;

  const directSelectStar = norm.match(/^select\s+\*\s+from\s+([a-z0-9_]+)(?:\s+limit\s+(\d+))?$/i);
  if (directSelectStar) {
    const matchedTbl = Object.keys(schemaEntry.tables).find(
      (t) => t.toLowerCase() === directSelectStar[1].toLowerCase()
    );
    if (matchedTbl) {
      const lim = directSelectStar[2] ? ` LIMIT ${parseInt(directSelectStar[2], 10)}` : "";
      return `SELECT * FROM ${quoteIdent(matchedTbl)}${lim}`;
    }
  }

  const tables = findMentionedTables(norm, schemaEntry.tables);
  if (tables.length !== 1) return null;
  const tbl = tables[0];
  const tblInfo = schemaEntry.tables[tbl];

  const eqSql = matchSingleEqualityFilter(rawQ, norm, tbl, tblInfo);
  if (eqSql && !/[><]/.test(norm) && !/\b(?:and|or|not|join|group|having|each|per)\b/.test(norm)) {
    return eqSql;
  }

  if (COMPLEX_DISQUALIFIERS.some((rx) => rx.test(norm))) {
    return null;
  }

  if (/^(?:count(?:\s+of)?|how\s+many|number\s+of)\b/.test(norm)) {
    return `SELECT COUNT(*) AS total_count FROM ${quoteIdent(tbl)}`;
  }

  const scalarSql = matchScalarAggregate(norm, tbl, tblInfo);
  if (scalarSql) {
    return scalarSql;
  }

  const limitMatch = norm.match(/\b(?:top|first|last|limit)\s+(\d+)\b/) || norm.match(/\b(\d+)\s+(?:highest|lowest|cheapest|most|oldest|newest)\b/);
  const limitNum = limitMatch ? Math.min(200, Math.max(1, parseInt(limitMatch[1], 10))) : null;

  const isDesc = /\b(?:desc|descending|highest|largest|biggest|most|richest|top|expensive|newest|oldest)\b/.test(norm);
  const isAsc = /\b(?:asc|ascending|lowest|smallest|cheapest|least|youngest)\b/.test(norm);
  const hasOrderCue = /\b(?:order\s+by|sort(?:\s+by)?|ordered\s+by|highest|lowest|cheapest|most\s+expensive|top\s+\d+)\b/.test(norm);

  if (hasOrderCue) {
    const orderCol = findBestColumnMatch(norm, tblInfo);
    if (!orderCol) {
      if (limitNum && !isDesc && !isAsc) {
        return `SELECT * FROM ${quoteIdent(tbl)} LIMIT ${limitNum}`;
      }
      return null;
    }
    const dir = isAsc && !isDesc ? "ASC" : "DESC";
    const limClause = limitNum ? ` LIMIT ${limitNum}` : "";
    return `SELECT * FROM ${quoteIdent(tbl)} ORDER BY ${quoteIdent(orderCol)} ${dir}${limClause}`;
  }

  if (/^(?:find|show|list|get|display|fetch|view|all)\b/.test(norm)) {
    const limClause = limitNum ? ` LIMIT ${limitNum}` : "";
    return `SELECT * FROM ${quoteIdent(tbl)}${limClause}`;
  }

  return null;
}
