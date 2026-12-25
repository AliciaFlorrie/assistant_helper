"""V4.8 compatible, relaxed template grounding (not a SQL semantic verifier).

Mandatory read-only / datasource whitelist / bind validation is unchanged.
Template source drift is a warning by default. Extra context tables are allowed
by default if they have cached schema metadata in the same datasource.
Owner-qualified SQL is not rewritten; compare physical base names only.
"""
import logging

from . import config, graph_store
from .oracle_tools import validate_sql
from .sql_parser import parse_readonly, physical_tables

log = logging.getLogger(__name__)


def _base_names(tables):
    return {str(t).strip().split('.')[-1].strip().strip('"').upper()
            for t in (tables or ()) if str(t).strip()}


def _mode(name, default, choices):
    value = config.env(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f'{name} must be one of {sorted(choices)}')
    return value


def check_generated_sql(datasource, sql, params, context_tables, primary_tables,
                        *, warnings_out=None):
    """Return sorted physical table names, compatible with V4.8 generator.

    Optional warnings_out list collects the same messages sent to worker logs.
    Existing callers need not change. Never relax validate_sql().
    """
    validate_sql(datasource, sql, params)
    ast = parse_readonly(sql, int(config.env('MAX_SQL_CHARS', '100000')))
    # Reuse scope-aware parser: excludes CTE names / derived table aliases.
    found = _base_names(physical_tables(ast))
    context = _base_names(context_tables)
    primary = _base_names(primary_tables)
    context_mode = _mode('TEMPLATE_GUARD_CONTEXT_MODE', 'verified',
                         {'verified', 'warn', 'strict'})
    source_mode = _mode('TEMPLATE_GUARD_SOURCE_MODE', 'warn', {'warn', 'strict'})

    def warn(message):
        log.warning('%s datasource=%s', message, datasource)
        if warnings_out is not None:
            warnings_out.append(message)

    extra = found - context
    if extra:
        if context_mode == 'strict':
            raise ValueError('SQL uses tables outside selected context: '
                             + str(sorted(extra)))
        if context_mode == 'verified':
            # No Oracle access. Only consult SQLite for newly referenced tables.
            missing = []
            for table in sorted(extra):
                meta = graph_store.get_table_metadata(datasource, table)
                if not meta or not meta.get('columns'):
                    missing.append(table)
            if missing:
                raise ValueError('Extra tables lack cached schema: ' + str(missing)
                                 + '. Select verified tables or sync schema.')
        warn('TABLE_CONTEXT_EXPANSION: ' + str(sorted(extra)))

    if primary and not found.intersection(primary):
        message = ('Template source replacement: generated SQL retains no primary '
                   'template table. primary=' + str(sorted(primary))
                   + '; actual=' + str(sorted(found))
                   + '. Business metric equivalence is not verified.')
        if source_mode == 'strict':
            raise ValueError(message)
        warn('TEMPLATE_SOURCE_DRIFT: ' + message)

    return sorted(found)
