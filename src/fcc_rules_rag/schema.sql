-- One schema per way of cutting the text, so they can be compared side by side.
create extension if not exists vector with schema public;
drop schema if exists :variant cascade;
create schema :variant;
set search_path to :variant, public;

create table passages (
    id        int primary key,
    section   text not null,
    path      text not null,         -- number of the first paragraph, "(a)(1)"
    content   text not null,         -- what is searched
    body      jsonb not null,        -- [[path, text], …], what may be quoted
    length    int,                   -- in terms, for BM25
    embedding halfvec(1024) not null
);

-- The word index: how often each word stem occurs in each passage.
create table postings (
    term    text not null,
    passage int not null references passages,
    count   int not null
);

create table terms (
    term text primary key,
    idf  double precision not null
);

create table corpus (passages int not null, average_length double precision not null);
