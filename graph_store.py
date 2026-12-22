"""SQLite incremental template knowledge: graph edges retain SQL provenance."""
import json
import os
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from . import config
from .sql_parser import parse_readonly, physical_scopes, bind_names

DB = Path(os.getenv('KNOWLEDGE_DB', 'data/knowledge.sqlite3'))

@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.executescript('''
    CREATE TABLE IF NOT EXISTS templates (
      id TEXT PRIMARY KEY, datasource TEXT NOT NULL, title TEXT NOT NULL,
      description TEXT NOT NULL, sql_text TEXT NOT NULL, tables_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS edges (
      template_id TEXT NOT NULL, edge_index INTEGER NOT NULL,
      source_table TEXT NOT NULL, target_table TEXT NOT NULL,
      predicate TEXT NOT NULL, join_kind TEXT NOT NULL,
      PRIMARY KEY (template_id, edge_index)
    );
    CREATE INDEX IF NOT EXISTS idx_edge_src ON edges(source_table);
    CREATE INDEX IF NOT EXISTS idx_edge_dst ON edges(target_table);
    CREATE TABLE IF NOT EXISTS table_metadata (
      datasource TEXT NOT NULL, table_name TEXT NOT NULL,
      description TEXT NOT NULL DEFAULT '', columns_json TEXT NOT NULL DEFAULT '[]',
      PRIMARY KEY(datasource,table_name)
    );
    CREATE TABLE IF NOT EXISTS template_sources (
      template_id TEXT PRIMARY KEY, datasource TEXT NOT NULL, source_key TEXT NOT NULL,
      source_file TEXT NOT NULL, statement_index INTEGER NOT NULL, source_line INTEGER NOT NULL,
      sql_hash TEXT NOT NULL, bind_names_json TEXT NOT NULL,
      auto_title TEXT NOT NULL, auto_description TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_template_source ON template_sources(datasource,source_key);
    CREATE TABLE IF NOT EXISTS table_description_baseline (
      datasource TEXT NOT NULL, table_name TEXT NOT NULL, auto_description TEXT NOT NULL,
      PRIMARY KEY(datasource,table_name)
    );
    ''')
    try:
        with conn:
            yield conn
    finally:
        conn.close()

def table_key(datasource, table):
    return f'{datasource}.{table.upper()}'

def inspect_sql(sql, datasource):
    from sqlglot import exp
    ast = parse_readonly(sql, int(config.env('MAX_SQL_CHARS', '100000')))
    tables, edges = set(), []
    for scope, aliases in physical_scopes(ast):
        tables.update(table_key(datasource, name) for name in aliases.values())
        for join in scope.expression.args.get('joins') or []:
            on = join.args.get('on')
            if on is None:
                continue
            refs = {aliases.get(c.table.upper()) for c in on.find_all(exp.Column) if c.table}
            if None in refs or len(refs) != 2:
                continue
            left, right = sorted(table_key(datasource, name) for name in refs)
            edges.append({'source_table':left, 'target_table':right,
                          'predicate':on.sql(dialect='oracle'),
                          'join_kind':str(join.args.get('kind') or 'INNER').upper()})
    if not tables:
        raise ValueError('No physical tables found in template')
    return sorted(tables), edges, bind_names(ast)


def extract(sql, datasource):
    tables, edges, _ = inspect_sql(sql, datasource)
    return tables, edges


def write_template(db, template_id, datasource, title, description, sql, tables, edges):
    db.execute('''INSERT INTO templates(id,datasource,title,description,sql_text,tables_json)
        VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET datasource=excluded.datasource,
        title=excluded.title,description=excluded.description,sql_text=excluded.sql_text,
        tables_json=excluded.tables_json''', (template_id,datasource,title,description,sql,json.dumps(tables)))
    db.execute('DELETE FROM edges WHERE template_id=?',(template_id,))
    for idx, edge in enumerate(edges):
        db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?)',(template_id,idx,edge['source_table'],edge['target_table'],edge['predicate'],edge['join_kind']))


def ingest(template_id, datasource, title, description, sql):
    # Legacy programmatic API; CLI uses the file-aware importer.
    tables, edges = extract(sql, datasource)
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        old = db.execute('SELECT datasource FROM templates WHERE id=?',(template_id,)).fetchone()
        if old and old['datasource'] != datasource:
            raise ValueError('Template ID already belongs to another datasource')
        if db.execute('SELECT 1 FROM template_sources WHERE template_id=?',(template_id,)).fetchone():
            raise ValueError('File-managed template: reimport the source file instead')
        write_template(db,template_id,datasource,title,description,sql,tables,edges)
    return {'id':template_id,'tables':tables,'edges':edges}

def search_tables(query, datasource=None, limit=8):
    tokens = [t.lower() for t in query.replace('_', ' ').split() if len(t)>1]
    with connect() as db:
        rows = db.execute('SELECT * FROM table_metadata').fetchall()
        templates = db.execute('SELECT * FROM templates').fetchall()
    out = {}
    for row in rows:
        if datasource and row['datasource'] != datasource: continue
        key = table_key(row['datasource'], row['table_name'])
        columns = json.loads(row['columns_json'])
        fields = ' '.join(str(c.get('name', '')) for c in columns)
        out[key] = {'table': key, 'description': row['description'] or fields, 'columns_count': len(columns)}
        out[key]['_search_fields'] = fields
    for row in templates:
        if datasource and row['datasource'] != datasource: continue
        for key in json.loads(row['tables_json']):
            out.setdefault(key, {'table':key, 'description':'', 'columns_count':0})
            out[key]['description'] += ' ' + row['description'][:200]
    for item in out.values():
        hay = (item['table']+' '+item['description']+' '+item.pop('_search_fields', '')).lower().replace('_',' ')
        item['score'] = sum(1 for token in tokens if token in hay)
    return sorted(out.values(), key=lambda x:(-x['score'],x['table']))[:limit]

def search_examples(query, datasource=None, limit=4):
    with connect() as db: rows = db.execute('SELECT t.*,s.bind_names_json FROM templates t LEFT JOIN template_sources s ON t.id=s.template_id').fetchall()
    tokens = [t.lower() for t in query.replace('_',' ').split() if len(t)>1]
    matches = []
    for row in rows:
        if datasource and row['datasource'] != datasource: continue
        hay = (row['title']+' '+row['description']+' '+row['tables_json']).lower().replace('_',' ')
        sql_hay = row['sql_text'].lower().replace('_',' ')
        score = 3*sum(t in hay for t in tokens) + sum(t in sql_hay for t in tokens)
        matches.append({'id':row['id'], 'datasource':row['datasource'], 'title':row['title'], 'description':row['description'], 'sql':row['sql_text'], 'score':score, **({'bind_names':json.loads(row['bind_names_json'])} if row['bind_names_json'] is not None else {})})
    return sorted(matches,key=lambda x:(-x['score'],x['id']))[:limit]

def find_paths(start, end, datasource, max_hops=3):
    """Breadth-first graph traversal; returns template-provenance per edge."""
    if not 1 <= max_hops <= 4: raise ValueError('max_hops must be 1..4')
    with connect() as db: rows = db.execute('SELECT * FROM edges').fetchall()
    adjacency = {}
    for r in rows:
        a,b = r['source_table'],r['target_table']
        if not (a.startswith(datasource+'.') and b.startswith(datasource+'.')): continue
        edge = dict(r)
        adjacency.setdefault(a,[]).append((b,edge))
        adjacency.setdefault(b,[]).append((a,edge))
    queue = [(start,[start],[])]
    paths = []
    while queue and len(paths)<5:
        node, visited, edges = queue.pop(0)
        if node == end:
            paths.append({'tables':visited,'joins':edges})
            continue
        if len(edges)>=max_hops: continue
        for nxt, edge in adjacency.get(node,[]):
            if nxt not in visited:
                queue.append((nxt,visited+[nxt],edges+[edge]))
    return paths

def get_table_metadata(datasource, table):
    with connect() as db:
        row = db.execute('SELECT * FROM table_metadata WHERE datasource=? AND table_name=?', (datasource,table.upper())).fetchone()
    return {'table':table_key(datasource,table), 'description':row['description'], 'columns':json.loads(row['columns_json'])} if row else None

def save_table_metadata(datasource,table, description, columns):
    auto = description or ' '.join(str(c.get('name', '')) for c in columns)
    key = (datasource,table.upper())
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        old = db.execute('SELECT description,columns_json FROM table_metadata WHERE datasource=? AND table_name=?',key).fetchone()
        baseline = db.execute('SELECT auto_description FROM table_description_baseline WHERE datasource=? AND table_name=?',key).fetchone()
        # Legacy descriptions are ambiguous: preserve nonempty text unless it is
        # the old generated field-name list. Future syncs track the auto baseline.
        previous_auto = baseline['auto_description'] if baseline else (' '.join(str(c.get('name','')) for c in json.loads(old['columns_json'])) if old else '')
        manual = old is not None and bool(old['description']) and old['description'] != previous_auto
        effective = old['description'] if manual else auto
        db.execute('REPLACE INTO table_metadata VALUES (?,?,?,?)',(*key,effective,json.dumps(columns)))
        db.execute('REPLACE INTO table_description_baseline VALUES (?,?,?)',(*key,auto))


def list_templates(datasource=None):
    with connect() as db:
        rows = db.execute('''SELECT t.id,t.datasource,t.title,t.description,s.source_file,
          s.statement_index,s.source_line,s.bind_names_json FROM templates t
          LEFT JOIN template_sources s ON t.id=s.template_id
          WHERE (? IS NULL OR t.datasource=?) ORDER BY t.datasource,t.id''',(datasource,datasource)).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        raw = item.pop('bind_names_json')
        item['bind_names'] = json.loads(raw) if raw is not None else None
        out.append(item)
    return out


def set_template_metadata(datasource, template_id, title=None, description=None, reset=False):
    if reset and (title is not None or description is not None):
        raise ValueError('Use --reset-auto without --title or --description')
    if not reset and title is None and description is None:
        raise ValueError('Specify --title, --description or --reset-auto')
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM templates WHERE datasource=? AND id=?',(datasource,template_id)).fetchone()
        if not row: raise ValueError('Template not found')
        if reset:
            src = db.execute('SELECT auto_title,auto_description FROM template_sources WHERE template_id=?',(template_id,)).fetchone()
            if not src: raise ValueError('No automatic baseline; reimport original file first')
            title, description = src['auto_title'],src['auto_description']
        title = row['title'] if title is None else title
        description = row['description'] if description is None else description
        db.execute('UPDATE templates SET title=?,description=? WHERE id=?',(title,description,template_id))
    return {'id':template_id,'datasource':datasource,'title':title,'description':description}


def set_table_description(datasource, table, description=None, reset=False):
    if reset == (description is not None):
        raise ValueError('Specify exactly one of --description or --reset-auto')
    key = (datasource,table.upper())
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        if reset:
            row = db.execute('SELECT auto_description FROM table_description_baseline WHERE datasource=? AND table_name=?',key).fetchone()
            if not row: raise ValueError('No automatic baseline; run sync-schema first')
            description = row['auto_description']
        db.execute('INSERT OR IGNORE INTO table_metadata(datasource,table_name) VALUES (?,?)',key)
        db.execute('UPDATE table_metadata SET description=? WHERE datasource=? AND table_name=?',(description,*key))
    return {'table':table_key(*key),'description':description}


def backup(destination):
    target = Path(destination)
    if target.exists() or target.resolve() == DB.resolve():
        raise ValueError('Backup destination must be a new file')
    target.parent.mkdir(parents=True,exist_ok=True)
    with connect() as db:
        out = sqlite3.connect(str(target))
        try:
            db.backup(out)
        finally:
            out.close()
    return {'backup':str(target)}


def get_template(datasource, template_id):
    with connect() as db:
        row = db.execute('SELECT * FROM templates WHERE datasource=? AND id=?', (datasource, template_id)).fetchone()
    if row is None:
        raise ValueError('Template not found for requested datasource')
    return dict(row)


def import_table_whitelist(datasource, source, conflict='ask', input_fn=input):
    """Admin-only import of UTF-8 CSV/TSV/JSON or a list of dictionaries.

    Required column: table_name (or table). Optional: description.
    conflict: ask, keep, replace. Blank descriptions never erase existing text.
    Run with other knowledge writers stopped; YAML and SQLite are separate stores.
    """
    import csv
    import re
    from . import datasources

    if conflict not in ('ask', 'keep', 'replace'):
        raise ValueError('conflict must be ask, keep or replace')
    allowed = set(datasources.get(datasource)['allowed_tables'])
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.suffix.lower() == '.json':
            records = json.loads(path.read_text(encoding='utf-8-sig'))
        elif path.suffix.lower() in ('.csv', '.tsv'):
            with path.open(encoding='utf-8-sig', newline='') as f:
                records = list(csv.DictReader(f, delimiter='\t' if path.suffix.lower()=='.tsv' else ','))
        else:
            raise ValueError('Supported formats: CSV, TSV, JSON')
    else:
        records = source
    if not isinstance(records, (list, tuple)):
        raise ValueError('Expected a list of table records')
    incoming = {}
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f'Invalid record {index}')
        record = {str(k).strip().lower(): v for k,v in record.items()}
        name = str(record.get('table_name') or record.get('table') or '').strip().upper()
        if not re.fullmatch(r'[A-Z][A-Z0-9_$#]{0,127}', name):
            raise ValueError(f'Invalid unqualified Oracle table name at record {index}: {name!r}')
        desc = record.get('description')
        if desc is not None and not isinstance(desc, str):
            raise ValueError(f'Description must be text at record {index}')
        desc = (desc or '').strip()
        if name in incoming and incoming[name] != desc:
            raise ValueError(f'Conflicting duplicate input: {name}')
        incoming[name] = desc
    with connect() as db:
        existing = {r['table_name']: r['description'] for r in db.execute(
            'SELECT table_name,description FROM table_metadata WHERE datasource=?', (datasource,))}
    changes, report = {}, []
    policy = conflict
    for name, new in incoming.items():
        old = existing.get(name, '') or ''
        if not new:
            action = 'kept' if old else 'empty'
        elif new == old:
            action = 'unchanged'
        elif not old.strip():
            changes[name] = new
            action = 'filled'
        else:
            choice = policy
            while choice == 'ask':
                print(f'\n{datasource}.{name}\nExisting: {old}\nIncoming: {new}')
                answer = input_fn('[k]eep / [r]eplace / keep [a]ll / replace all [b] / [q]uit (default k): ').strip().lower()
                if answer in ('', 'k'): choice = 'keep'
                elif answer == 'r': choice = 'replace'
                elif answer == 'a': policy = choice = 'keep'
                elif answer == 'b': policy = choice = 'replace'
                elif answer == 'q': return {'status':'cancelled','tables':[]}
            if choice == 'replace':
                changes[name] = new
                action = 'replaced'
            else:
                action = 'kept'
        report.append({'table':name,'whitelist':'existing' if name in allowed else 'new','description':action})
    # All validation and interactive decisions happen before writes.
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        for name in incoming:
            row = db.execute('SELECT description FROM table_metadata WHERE datasource=? AND table_name=?',(datasource,name)).fetchone()
            if (row['description'] if row else None) != existing.get(name):
                raise RuntimeError(f'Description changed concurrently: {name}; rerun import')
            db.execute('INSERT OR IGNORE INTO table_metadata(datasource,table_name) VALUES (?,?)',(datasource,name))
            if name in changes:
                db.execute('UPDATE table_metadata SET description=? WHERE datasource=? AND table_name=?',(changes[name],datasource,name))
        # YAML failure rolls back SQLite. A subsequent SQLite commit failure
        # may leave YAML additions; rerunning is safe. No cross-file atomicity.
        added = datasources.add_allowed_tables(datasource, incoming.keys())
    return {'status':'ok','datasource':datasource,'added_tables':added,'tables':report}
