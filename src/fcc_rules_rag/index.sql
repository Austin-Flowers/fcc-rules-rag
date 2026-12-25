insert into postings
select t.lexeme, p.id, cardinality(t.positions)
from passages p, unnest(to_tsvector('english', p.content)) t;

update passages p set length = n.length
from (select passage, sum(count) as length from postings group by passage) n
where n.passage = p.id;

insert into corpus select count(*), avg(length) from passages;

insert into terms
select term, ln(1 + (c.passages - count(*) + 0.5) / (count(*) + 0.5))
from postings, corpus c group by term, c.passages;

create index on postings (term) include (passage, count);
create index on passages using hnsw (embedding halfvec_ip_ops) with (m = 16, ef_construction = 128);
create index on passages using gin (to_tsvector('english', content));
analyze;
