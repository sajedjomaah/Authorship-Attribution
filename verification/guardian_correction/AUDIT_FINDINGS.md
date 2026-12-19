# Targeted Guardian author-identification audit

All284primary articles were screened in full and their beginnings/endings reviewed. All32automated candidate signals in20articles were reviewed. The screen covered all13candidate full names (including accent-insensitive confirmation),surnames at boundaries,explicit byline patterns,metadata/biography markers,standalone name-like blocks,URLs,emails,handles,initials and raw author-tag attributes. Context excerpts remain local/ignored;this report publishes metadata only. The reviewer was an AI assistant,not an independent human annotator.

## Confirmed cases:8articles

One terminal full-name signature,one explicitly named More-from footer,and six terminal author-branded website addresses are confirmed non-editorial identity cues. The website identifies itself as [George Monbiot](https://www.monbiot.com/);this source check corroborates the domain identity and did not acquire another authorship dataset.

|Record suffix under Guardian/Guardian_original/|Type|A role|B role|Removed characters|
|---|---|---|---|---:|
|UK/peterpreston/007.txt|terminal_full_author_signature|validation|validation|17|
|World/nickcohen/004.txt|named_more_from_footer|train|test|96|
|World/georgemonbiot/001.txt|terminal_author_website|train|test|15|
|World/georgemonbiot/002.txt|terminal_author_website|train|test|15|
|World/georgemonbiot/004.txt|terminal_author_website|test|test|15|
|World/georgemonbiot/005.txt|terminal_author_website|test|test|15|
|World/georgemonbiot/006.txt|terminal_author_website|test|test|15|
|World/georgemonbiot/010.txt|terminal_author_website|train|test|15|

8/284articles (2.82%) contain confirmed cues:6GeorgeMonbiot,1PeterPreston,1NickCohen. Topics:7World,1UK,0Politics. A:4training,1validation,3test. B:0training,1validation,7test. Counts refer to the same eight articles assigned differently across protocols,not16independent articles.

## Uncertain case:retain pending source-policy decision

World/catherinebennett/001.txt contains a final activity box with two first-name labels associated with reading/watching. The box may be an editorial author-attribution component or part of the authored column. The archive alone does not establish that boundary sufficiently to justify automatic deletion. It is Atraining/Btest. The strict eight-record candidate retains this article byte-for-byte at the field/text level. Before inspecting model effects,decide whether to retain it with disclosure or approve removing only the two attribution-name labels while preserving the ancillary prose in a separately re-frozen revision. Do not choose the treatment based on test accuracy.

## Reviewed non-cases and out-of-scope material

Five full-name mentions of other candidate authors are legitimate discussion/quotation references and remain. An inline link describing another writer and a link used in an argument remain. An adjective matching Young and a By-the-time opening were false positives. No explicit matching email,social handle,raw author-profile tag,author-biography marker or standalone initials were found by the additional defined screens.

The all-boundary review also noted correction/apology notices,generic related-story navigation,an audio promotion crediting a different journalist,a book citation and an ambiguous trailing subheading. These do not directly identify the target author and are not removed in this targeted correction. They remain potential source/formatting limitations. See secondary_boundary_findings.csv. Natural autobiographical writing or book references are not scrubbed simply because identity could be inferred from world knowledge.

No unresolved candidate beyond the one activity box was identified within this audit scope. This is not proof that every latent identity,editing or topic cue has been eliminated. The audit does not establish whether a model exploited any cue or quantify an accuracy effect.

## Evidence and decision trace

- all_article_review_ledger.csv:coverage,source hashes and disposition for every article.
- reviewed_candidate_ledger.csv:all32signals,their classification and removal/retention rationale.
- additional_screen_coverage.csv:five additional pattern families across every article.
- data/guardian_prepared_authorid_v1/diagnostics/correction_ledger.csv:exact raw suffix spans,removed-substring hashes and before/after metadata.
- The initial two-case Phase5report is preserved as historical evidence;this broader audit supersedes its count,not its original observations.
