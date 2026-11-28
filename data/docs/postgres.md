# PostgreSQL basics

PostgreSQL is a relational database that stores rows in tables and is queried with SQL.

## Indexes

An index speeds up lookups on a column at the cost of slower writes and more disk space. Create an index on columns used often in WHERE clauses or joins. Use EXPLAIN ANALYZE to see whether a query uses an index.

## Transactions

A transaction groups several statements so they all succeed or all fail. Use BEGIN and COMMIT, and ROLLBACK to cancel. Backups are made with pg_dump.
