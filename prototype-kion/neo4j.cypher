// Run each statement separately in Neo4j Query, on the existing kion-learning instance.
// These statements add Genre nodes/edges and do not replace User, Movie or WATCHED.

CREATE CONSTRAINT genre_name IF NOT EXISTS
FOR (g:Genre) REQUIRE g.name IS UNIQUE;

MATCH (m:Movie)
WHERE m.genres IS NOT NULL
UNWIND split(m.genres, ',') AS raw_genre
WITH m, toLower(trim(raw_genre)) AS genre_name
WHERE genre_name <> ''
MERGE (g:Genre {name: genre_name})
MERGE (m)-[:IN_GENRE]->(g);

// Verify the sample import and the genre expansion.
MATCH (u:User) RETURN count(u) AS users;
MATCH (m:Movie) RETURN count(m) AS movies;
MATCH ()-[r:WATCHED]->() RETURN count(r) AS watched_relationships;
MATCH (g:Genre) RETURN count(g) AS genres;
MATCH ()-[r:IN_GENRE]->() RETURN count(r) AS in_genre_relationships;

// A concrete recommendation for user 705 on the imported learning sample.
// Each path means: user watched a source film in a genre that a candidate shares.
MATCH (u:User {user_id: 705})-[w:WATCHED]->(source:Movie)
      -[:IN_GENRE]->(g:Genre)<-[:IN_GENRE]-(candidate:Movie)
WHERE NOT EXISTS { MATCH (u)-[:WATCHED]->(candidate) }
WITH candidate, count(*) AS matching_paths,
     collect(DISTINCT g.name) AS shared_genres,
     collect(DISTINCT source.title) AS source_films
RETURN candidate.item_id AS item_id, candidate.title AS title,
       matching_paths, shared_genres, source_films[0..3] AS examples_from_history
ORDER BY matching_paths DESC, item_id
LIMIT 10;

// Examine one actual explanation path for a proposed film (replace 5732 if needed).
MATCH (u:User {user_id: 705})-[:WATCHED]->(source:Movie)
      -[:IN_GENRE]->(g:Genre)<-[:IN_GENRE]-(candidate:Movie {item_id: 5732})
RETURN u, source, g, candidate
LIMIT 20;
