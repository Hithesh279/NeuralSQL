const SQL_JS_CDN = "https://cdn.jsdelivr.net/npm/sql.js@1.14.2/dist/";
const ROW_CAP = 200;
const GLOSSARY_STORAGE_KEY = "neuralsql_static_glossary_v1";

let sqlJsFactory = null;
const databases = {};
const builtinBaselines = {};
const schemaCatalog = {};
let activeSqlConnections = {};

function quoteIdent(name) {
  return '"' + String(name).replace(/"/g, '""') + '"';
}

function stripLeadingSqlComments(sql) {
  let txt = String(sql || "").trimStart();
  while (true) {
    if (txt.startsWith("--")) {
      const nl = txt.indexOf("\n");
      txt = nl === -1 ? "" : txt.slice(nl + 1).trimStart();
    } else if (txt.startsWith("/*")) {
      const end = txt.indexOf("*/");
      txt = end === -1 ? "" : txt.slice(end + 2).trimStart();
    } else {
      break;
    }
  }
  return txt;
}

function mapSqliteType(colType) {
  const up = String(colType || "TEXT").toUpperCase();
  if (up.includes("INT") || up.includes("BOOL")) return "INTEGER";
  if (up.includes("DECIMAL") || up.includes("FLOAT") || up.includes("REAL") || up.includes("DOUBLE") || up.includes("NUMERIC")) return "REAL";
  return "TEXT";
}

function loadSavedGlossaries() {
  try {
    const raw = localStorage.getItem(GLOSSARY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function persistGlossary(dbId, notes) {
  try {
    const all = loadSavedGlossaries();
    all[dbId] = notes;
    localStorage.setItem(GLOSSARY_STORAGE_KEY, JSON.stringify(all));
  } catch {
  }
}

function loadSqlJsScript() {
  if (window.initSqlJs) {
    return Promise.resolve(window.initSqlJs);
  }
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = `${SQL_JS_CDN}sql-wasm.js`;
    script.async = true;
    script.onload = () => {
      if (window.initSqlJs) resolve(window.initSqlJs);
      else reject(new Error("sql.js failed to expose initSqlJs"));
    };
    script.onerror = () => reject(new Error("Failed to load sql-wasm.js from jsDelivr CDN"));
    document.head.appendChild(script);
  });
}

export async function initSqlEngine(schemasUrl = "./data/schemas.json") {
  const [initFn, resp] = await Promise.all([loadSqlJsScript(), fetch(schemasUrl)]);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${schemasUrl} (${resp.status})`);
  }
  const [SQL, payload] = await Promise.all([
    initFn({ locateFile: (file) => `${SQL_JS_CDN}${file}` }),
    resp.json(),
  ]);
  sqlJsFactory = SQL;

  const savedGlossaries = loadSavedGlossaries();
  const rawDbs = payload.databases || {};
  for (const [dbId, entry] of Object.entries(rawDbs)) {
    const customGlossary = Array.isArray(savedGlossaries[dbId]) ? savedGlossaries[dbId] : entry.glossary || [];
    const baseline = {
      ...entry,
      is_custom: false,
      is_customized_builtin: false,
      glossary: customGlossary,
    };
    builtinBaselines[dbId] = baseline;
    schemaCatalog[dbId] = { ...baseline };
  }
  return schemaCatalog;
}

export function getSchemaCatalog() {
  return schemaCatalog;
}

export function getSchemaEntry(dbId) {
  return schemaCatalog[dbId] || null;
}

function ensureDatabaseConnection(dbId) {
  if (!sqlJsFactory) {
    throw new Error("SQLite WASM engine is still initializing.");
  }
  if (activeSqlConnections[dbId]) {
    return activeSqlConnections[dbId];
  }
  const entry = schemaCatalog[dbId];
  if (!entry) {
    throw new Error(`Unknown database '${dbId}'.`);
  }
  if (databases[dbId]) {
    activeSqlConnections[dbId] = databases[dbId];
    return databases[dbId];
  }
  const db = new sqlJsFactory.Database();
  db.run(entry.ddl);
  if (Array.isArray(entry.seed_sql) && entry.seed_sql.length > 0) {
    db.run("BEGIN TRANSACTION;");
    for (const stmt of entry.seed_sql) {
      db.run(stmt);
    }
    db.run("COMMIT;");
  }
  activeSqlConnections[dbId] = db;
  return db;
}

function introspectConnection(db, dbId, displayName, glossary = []) {
  const tablesRes = db.exec("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';");
  const tableRows = tablesRes[0]?.values || [];
  const tables = {};
  const foreignKeys = {};
  const ddlParts = [];

  for (const [tblName, tblSql] of tableRows) {
    if (tblSql) ddlParts.push(`${String(tblSql).trim()};`);
    const infoRes = db.exec(`PRAGMA table_info(${quoteIdent(tblName)});`);
    const cols = [];
    let pk = null;
    for (const row of infoRes[0]?.values || []) {
      const colName = String(row[1]);
      const colType = String(row[2] || "TEXT").toUpperCase();
      let stdType = "VARCHAR(100)";
      if (colType.includes("INT")) stdType = "INT";
      else if (colType.includes("REAL") || colType.includes("FLOAT") || colType.includes("DEC") || colType.includes("NUM")) stdType = "DECIMAL";
      else if (colType.includes("DATE") || colType.includes("TIME")) stdType = "DATE";
      else if (colType.includes("BOOL")) stdType = "BOOLEAN";
      cols.push([colName, stdType]);
      if (row[5]) pk = colName;
    }
    tables[tblName] = {
      columns: cols,
      primary_key: pk || (cols[0] ? cols[0][0] : "id"),
    };

    const fkRes = db.exec(`PRAGMA foreign_key_list(${quoteIdent(tblName)});`);
    const fkList = [];
    for (const row of fkRes[0]?.values || []) {
      fkList.push([String(row[2]), String(row[3]), String(row[4] || "id")]);
    }
    if (fkList.length > 0) {
      foreignKeys[tblName] = fkList;
    }
  }

  const tableNames = Object.keys(tables);
  const firstTbl = tableNames[0] || "records";
  const starterQuestions = [
    { question: `Find all ${firstTbl}`, sql: `SELECT * FROM ${quoteIdent(firstTbl)} LIMIT 200` },
    { question: `Count of ${firstTbl}`, sql: `SELECT COUNT(*) AS total_count FROM ${quoteIdent(firstTbl)}` },
  ];
  const firstCols = tables[firstTbl]?.columns || [];
  if (firstCols.length > 1) {
    starterQuestions.push({
      question: `Show ${firstCols[1][0]} from ${firstTbl}`,
      sql: `SELECT ${quoteIdent(firstCols[1][0])} FROM ${quoteIdent(firstTbl)} LIMIT 50`,
    });
  }

  return {
    db_id: dbId,
    display_name: displayName || dbId,
    is_custom: true,
    tables,
    foreign_keys: foreignKeys,
    ddl: ddlParts.join("\n\n"),
    glossary,
    starter_questions: starterQuestions,
  };
}

function sanitizeIdentifier(raw, fallback = "custom_db") {
  const cleaned = String(raw || "").trim().toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
  if (!cleaned) return fallback;
  return /^[0-9]/.test(cleaned) ? `t_${cleaned}` : cleaned.slice(0, 64);
}

function parseCsvText(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch !== "\r") {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

function inferCsvColumnTypes(headers, dataRows) {
  return headers.map((header, idx) => {
    let sawValue = false;
    let allInt = true;
    let allReal = true;
    for (let r = 0; r < Math.min(dataRows.length, 200); r++) {
      const val = (dataRows[r][idx] || "").trim();
      if (!val) continue;
      sawValue = true;
      if (!/^-?\d+$/.test(val)) allInt = false;
      if (!/^-?\d+(\.\d+)?$/.test(val)) allReal = false;
    }
    const sqlType = sawValue ? (allInt ? "INTEGER" : allReal ? "REAL" : "TEXT") : "TEXT";
    return [sanitizeIdentifier(header, `col_${idx + 1}`), sqlType];
  });
}

export function registerCustomSqliteBytes(dbIdRaw, displayName, buffer, glossary = []) {
  if (!sqlJsFactory) throw new Error("SQLite WASM engine is not ready.");
  const dbId = sanitizeIdentifier(dbIdRaw);
  if (schemaCatalog[dbId] && !schemaCatalog[dbId].is_custom) {
    throw new Error(`Database ID '${dbId}' is reserved by a built-in schema.`);
  }
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.slice(0, 15));
  if (magic !== "SQLite format 3") {
    throw new Error("Invalid file: expected a SQLite 3 database binary.");
  }
  const db = new sqlJsFactory.Database(bytes);
  const entry = introspectConnection(db, dbId, displayName || dbId, glossary);
  if (Object.keys(entry.tables).length === 0) {
    db.close();
    throw new Error("Uploaded SQLite file contains no tables.");
  }
  if (activeSqlConnections[dbId]) activeSqlConnections[dbId].close();
  databases[dbId] = db;
  activeSqlConnections[dbId] = db;
  schemaCatalog[dbId] = entry;
  return entry;
}

export function createCustomDbFromSqlScript(dbIdRaw, displayName, sqlScript, glossary = []) {
  if (!sqlJsFactory) throw new Error("SQLite WASM engine is not ready.");
  const dbId = sanitizeIdentifier(dbIdRaw);
  if (schemaCatalog[dbId] && !schemaCatalog[dbId].is_custom) {
    throw new Error(`Database ID '${dbId}' is reserved by a built-in schema.`);
  }
  const db = new sqlJsFactory.Database();
  try {
    db.run(sqlScript);
    const entry = introspectConnection(db, dbId, displayName || dbId, glossary);
    if (Object.keys(entry.tables).length === 0) {
      throw new Error("SQL script did not create any tables.");
    }
    if (activeSqlConnections[dbId]) activeSqlConnections[dbId].close();
    databases[dbId] = db;
    activeSqlConnections[dbId] = db;
    schemaCatalog[dbId] = entry;
    return entry;
  } catch (err) {
    db.close();
    throw err;
  }
}

export async function createCustomDbFromCsvFiles(dbIdRaw, displayName, fileList, glossary = []) {
  if (!sqlJsFactory) throw new Error("SQLite WASM engine is not ready.");
  const dbId = sanitizeIdentifier(dbIdRaw);
  if (schemaCatalog[dbId] && !schemaCatalog[dbId].is_custom) {
    throw new Error(`Database ID '${dbId}' is reserved by a built-in schema.`);
  }
  const db = new sqlJsFactory.Database();
  const usedNames = new Set();

  try {
    for (const file of fileList) {
      const text = await file.text();
      const parsed = parseCsvText(text);
      if (parsed.length === 0 || parsed[0].length === 0) continue;

      const baseStem = sanitizeIdentifier(file.name.replace(/\.[^.]+$/, ""), "table");
      let tblName = baseStem;
      let suffix = 2;
      while (usedNames.has(tblName)) {
        tblName = `${baseStem}_${suffix++}`;
      }
      usedNames.add(tblName);

      const headers = parsed[0];
      const dataRows = parsed.slice(1);
      const cols = inferCsvColumnTypes(headers, dataRows);
      const colDefs = cols.map(([cName, cType]) => `${quoteIdent(cName)} ${cType}`).join(", ");
      db.run(`CREATE TABLE ${quoteIdent(tblName)} (${colDefs});`);

      if (dataRows.length > 0) {
        const placeholders = cols.map(() => "?").join(", ");
        const stmt = db.prepare(`INSERT INTO ${quoteIdent(tblName)} VALUES (${placeholders});`);
        db.run("BEGIN TRANSACTION;");
        for (const r of dataRows) {
          const bound = cols.map(([, cType], idx) => {
            const raw = idx < r.length ? r[idx].trim() : "";
            if (raw === "") return null;
            if (cType === "INTEGER") return parseInt(raw, 10);
            if (cType === "REAL") return parseFloat(raw);
            return r[idx];
          });
          stmt.run(bound);
        }
        db.run("COMMIT;");
        stmt.free();
      }
    }

    const entry = introspectConnection(db, dbId, displayName || dbId, glossary);
    if (Object.keys(entry.tables).length === 0) {
      throw new Error("CSV import produced no valid tables.");
    }
    if (activeSqlConnections[dbId]) activeSqlConnections[dbId].close();
    databases[dbId] = db;
    activeSqlConnections[dbId] = db;
    schemaCatalog[dbId] = entry;
    return entry;
  } catch (err) {
    db.close();
    throw err;
  }
}

export function deleteCustomDb(dbId) {
  const entry = schemaCatalog[dbId];
  if (!entry || !entry.is_custom) return false;
  if (activeSqlConnections[dbId]) {
    activeSqlConnections[dbId].close();
    delete activeSqlConnections[dbId];
  }
  delete databases[dbId];
  delete schemaCatalog[dbId];
  return true;
}

function syncIntrospectedSchema(db, dbId) {
  const existing = schemaCatalog[dbId];
  const updated = introspectConnection(db, dbId, existing.display_name, existing.glossary || []);
  updated.is_custom = Boolean(existing.is_custom);
  updated.is_customized_builtin = !existing.is_custom;
  if (!existing.is_custom && Array.isArray(existing.starter_questions)) {
    updated.starter_questions = existing.starter_questions;
  }
  schemaCatalog[dbId] = updated;
  return updated;
}

export function customizeDbWithSql(dbId, sqlScript) {
  const db = ensureDatabaseConnection(dbId);
  db.run(sqlScript);
  return syncIntrospectedSchema(db, dbId);
}

export async function addCsvToDb(dbId, fileList) {
  const db = ensureDatabaseConnection(dbId);
  for (const file of fileList) {
    const text = await file.text();
    const parsed = parseCsvText(text);
    if (parsed.length === 0 || parsed[0].length === 0) continue;
    const tblName = sanitizeIdentifier(file.name.replace(/\.[^.]+$/, ""), "table");
    const headers = parsed[0];
    const dataRows = parsed.slice(1);
    const cols = inferCsvColumnTypes(headers, dataRows);
    const colDefs = cols.map(([cName, cType]) => `${quoteIdent(cName)} ${cType}`).join(", ");
    db.run(`DROP TABLE IF EXISTS ${quoteIdent(tblName)};`);
    db.run(`CREATE TABLE ${quoteIdent(tblName)} (${colDefs});`);
    if (dataRows.length > 0) {
      const placeholders = cols.map(() => "?").join(", ");
      const stmt = db.prepare(`INSERT INTO ${quoteIdent(tblName)} VALUES (${placeholders});`);
      db.run("BEGIN TRANSACTION;");
      for (const r of dataRows) {
        const bound = cols.map(([, cType], idx) => {
          const raw = idx < r.length ? r[idx].trim() : "";
          if (raw === "") return null;
          if (cType === "INTEGER") return parseInt(raw, 10);
          if (cType === "REAL") return parseFloat(raw);
          return r[idx];
        });
        stmt.run(bound);
      }
      db.run("COMMIT;");
      stmt.free();
    }
  }
  return syncIntrospectedSchema(db, dbId);
}

export function resetBuiltinDb(dbId) {
  const base = builtinBaselines[dbId];
  if (!base) return false;
  if (activeSqlConnections[dbId]) {
    activeSqlConnections[dbId].close();
    delete activeSqlConnections[dbId];
  }
  const saved = loadSavedGlossaries();
  const glossary = Array.isArray(saved[dbId]) ? saved[dbId] : base.glossary || [];
  schemaCatalog[dbId] = { ...base, glossary };
  return true;
}

export function saveGlossaryNotes(dbId, notes) {
  const entry = schemaCatalog[dbId];
  if (!entry) throw new Error(`Database '${dbId}' not found.`);
  const cleaned = (notes || []).map((n) => String(n).trim()).filter(Boolean);
  entry.glossary = cleaned;
  persistGlossary(dbId, cleaned);
  return cleaned;
}

export function runQuery(dbId, sql, { readOnly = true, rowCap = ROW_CAP } = {}) {
  const t0 = performance.now();
  try {
    const cleaned = String(sql || "").trim().replace(/;+\s*$/, "");
    if (!cleaned) {
      return {
        success: false,
        columns: [],
        rows: [],
        rowCount: 0,
        totalRowCount: 0,
        truncated: false,
        execMs: Number((performance.now() - t0).toFixed(2)),
        error: "Empty SQL query.",
      };
    }

    const effective = stripLeadingSqlComments(cleaned).toUpperCase();
    const isReadStmt = /^(SELECT|WITH|EXPLAIN|PRAGMA)\b/.test(effective);
    if (readOnly && !isReadStmt) {
      return {
        success: false,
        columns: [],
        rows: [],
        rowCount: 0,
        totalRowCount: 0,
        truncated: false,
        execMs: Number((performance.now() - t0).toFixed(2)),
        error: "Read-only query mode blocked a mutating SQL statement.",
      };
    }

    const db = ensureDatabaseConnection(dbId);
    const results = db.exec(cleaned);
    const execMs = Number((performance.now() - t0).toFixed(2));

    if (!results || results.length === 0) {
      if (!isReadStmt && schemaCatalog[dbId]) {
        syncIntrospectedSchema(db, dbId);
      }
      return {
        success: true,
        columns: isReadStmt ? [] : ["Status"],
        rows: isReadStmt ? [] : [["Executed successfully"]],
        rowCount: isReadStmt ? 0 : 1,
        totalRowCount: isReadStmt ? 0 : 1,
        truncated: false,
        execMs,
        error: null,
      };
    }

    const lastResult = results[results.length - 1];
    const totalRowCount = lastResult.values.length;
    const truncated = totalRowCount > rowCap;
    const cappedRows = lastResult.values.slice(0, rowCap);

    return {
      success: true,
      columns: lastResult.columns,
      rows: cappedRows,
      rowCount: cappedRows.length,
      totalRowCount,
      truncated,
      execMs,
      error: null,
    };
  } catch (err) {
    return {
      success: false,
      columns: [],
      rows: [],
      rowCount: 0,
      totalRowCount: 0,
      truncated: false,
      execMs: Number((performance.now() - t0).toFixed(2)),
      error: err?.message || String(err),
    };
  }
}

export function getPreviewData(dbId, limit = null) {
  const entry = schemaCatalog[dbId];
  if (!entry) return {};
  const preview = {};
  const limitClause = limit && Number(limit) > 0 ? ` LIMIT ${Number(limit)}` : "";
  for (const tblName of Object.keys(entry.tables || {})) {
    const res = runQuery(dbId, `SELECT * FROM ${quoteIdent(tblName)}${limitClause}`, { readOnly: true });
    if (res.success) {
      preview[tblName] = {
        columns: res.columns,
        rows: res.rows,
        totalRowCount: res.totalRowCount ?? res.rows.length,
        truncated: Boolean(res.truncated),
      };
    }
  }
  return preview;
}

export function getSchemaGroundingContext(dbId, tableNames = null) {
  const entry = schemaCatalog[dbId];
  if (!entry || !sqlJsFactory) return "";
  let db;
  try {
    db = ensureDatabaseConnection(dbId);
  } catch {
    return "";
  }

  const targetTables = (Array.isArray(tableNames) && tableNames.length > 0
    ? tableNames
    : Object.keys(entry.tables || {})
  ).slice(0, 6);

  const lines = [];
  for (const tblName of targetTables) {
    const cols = entry.tables?.[tblName]?.columns || [];
    let res;
    try {
      res = db.exec(`SELECT * FROM ${quoteIdent(tblName)} LIMIT 15`);
    } catch {
      continue;
    }
    const rows = res[0]?.values || [];
    if (rows.length === 0) continue;

    const previewRow = rows[0].map((v) => {
      if (typeof v === "string" && v.length > 36) return `${v.slice(0, 33)}...`;
      return v;
    });
    lines.push(`- ${tblName} sample row: ${JSON.stringify(previewRow)}`);

    for (let cIdx = 0; cIdx < cols.length; cIdx++) {
      const [colName, colType] = cols[cIdx];
      const upType = String(colType || "").toUpperCase();
      if (
        upType.includes("INT") ||
        upType.includes("DEC") ||
        upType.includes("FLOAT") ||
        upType.includes("REAL") ||
        upType.includes("NUM") ||
        upType.includes("DATE") ||
        upType.includes("TIME")
      ) {
        continue;
      }
      const uniq = new Set();
      for (const r of rows) {
        const val = r[cIdx];
        if (typeof val === "string") {
          const trimmed = val.trim();
          if (trimmed && trimmed.length <= 28) {
            uniq.add(trimmed);
          }
        }
      }
      if (uniq.size >= 1 && uniq.size <= 6) {
        lines.push(`- ${tblName}.${colName} values: ${JSON.stringify(Array.from(uniq).sort())}`);
      }
    }
  }
  return lines.join("\n").slice(0, 2400);
}

export function getBrain1Input(dbId) {
  const entry = schemaCatalog[dbId];
  if (!entry) return null;
  const seedSql = Array.isArray(entry.seed_sql) ? entry.seed_sql : [];
  const sampleRows = {};
  if (entry.is_custom || entry.is_customized_builtin || seedSql.length === 0) {
    const conn = ensureDatabaseConnection(dbId);
    for (const tblName of Object.keys(entry.tables || {})) {
      try {
        const res = conn.exec(`SELECT * FROM ${quoteIdent(tblName)} LIMIT 25`);
        if (res[0]?.values?.length) {
          sampleRows[tblName] = res[0].values;
        }
      } catch {
      }
    }
  }
  return {
    schema_dict: {
      db_name: dbId,
      tables: entry.tables || {},
      foreign_keys: entry.foreign_keys || {},
      ddl: entry.ddl || "",
      ...(Object.keys(sampleRows).length > 0 ? { sample_rows: sampleRows } : {}),
    },
    seed_sql: seedSql,
  };
}

export function buildAutoChartModel(columns, rows) {
  if (!Array.isArray(columns) || columns.length < 2 || !Array.isArray(rows) || rows.length < 2) {
    return null;
  }
  let labelIdx = -1;
  let valIdx = -1;

  for (let c = 0; c < columns.length; c++) {
    const colLow = String(columns[c] || "").toLowerCase();
    const nonNull = rows.map((r) => r[c]).filter((v) => v !== null && v !== undefined);
    const allNum = nonNull.length > 0 && nonNull.every((v) => typeof v === "number" && !Number.isNaN(v));
    if (!allNum && labelIdx === -1) {
      labelIdx = c;
    } else if (allNum && colLow !== "id" && !colLow.endsWith("_id") && valIdx === -1) {
      valIdx = c;
    }
  }

  if (labelIdx === -1) labelIdx = 0;
  if (valIdx === -1 || valIdx === labelIdx) return null;

  const slice = rows.slice(0, 12);
  const maxVal = Math.max(1e-9, ...slice.map((r) => Math.abs(Number(r[valIdx]) || 0)));
  return {
    labelCol: columns[labelIdx],
    valueCol: columns[valIdx],
    items: slice.map((r) => {
      const num = Number(r[valIdx]) || 0;
      return {
        label: String(r[labelIdx] ?? "N/A"),
        value: num,
        pct: Math.max(2, Math.round((Math.abs(num) / maxVal) * 100)),
      };
    }),
  };
}

export function exportRowsToCsv(columns, rows) {
  const esc = (v) => {
    if (v === null || v === undefined) return "";
    const s = String(v);
    if (s.includes(",") || s.includes('"') || s.includes("\n") || s.includes("\r")) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  };
  let csv = `${columns.map(esc).join(",")}\n`;
  for (const row of rows) {
    csv += `${row.map(esc).join(",")}\n`;
  }
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `neuralsql_static_${Date.now()}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
