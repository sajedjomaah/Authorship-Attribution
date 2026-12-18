# Guardian corpus: Phase 3 usage review

Reviewed: 13 November 2026. Decision: **training permission not established; keep dataset fitting disabled.** Phase 3 implementation is present, but the real-data experiment is incomplete.

## Sources and findings

- The [original dataset card](https://huggingface.co/datasets/Efstathios/guardian_authorship) labels the license unknown and provides no substantive licensing information. The project's cached card, API metadata, and loader correspond to revision `c597cae2314ea05de6792a5a7d5f1185f639d2a0`. The cached loader has an Apache-2.0 code header and points to a Dropbox archive; that header does not establish rights in the newspaper texts. Inspection of the cached ZIP's file names found no license, licence, README, or terms file. No new corpus download was performed.
- [Stamatatos 2013, section III and footnotes 20–21](https://icsdweb.aegean.gr/stamatatos/papers/JLP2013.pdf) describes API collection and removal of titles, author names, dates, tags, and images. It documents provenance and research use, not a grant to this project. [Stamatatos 2017, section 5.1](https://aclanthology.org/E17-1107.pdf) describes the capped Guardian subset used for cross-topic attribution. Published experiments do not establish transferable rights for later users.
- [Guardian site terms, section 3](https://www.theguardian.com/help/terms-of-service): machine-learning use requires prior written approval.
- [Guardian Open Platform terms, section 6(g)](https://www.theguardian.com/open-platform/terms-and-conditions): ML and text/data mining are restricted.
- [Open Licence Terms](https://www.theguardian.com/info/2022/nov/01/open-licence-terms): conditional coursework reuse; attribution, bylines and links must be retained.
- The [licensing FAQ](https://licensing.theguardian.com/frequently-asked-questions) directs coursework users to that Open Licence. The [API access page](https://open-platform.theguardian.com/access/) advertises free non-commercial developer access, including dissertations. These statements must be read with the actual conditions; access is not evidence that this historical third-party archive is cleared for model fitting.
- In a [public academic NLP permission inquiry](https://groups.google.com/g/guardian-api-talk/c/23KRpGToOBk), the Guardian API team referred the researcher to licensing. Its final visible reply, dated 18 September 2024, says the request was under inspection; no approval is visible. This supports requesting a specific decision, not treating the conversation as authorization for this project.

## Exact unresolved issue

No reviewed document establishes that this student may fit TF-IDF and multiclass Logistic Regression to these locally held, third-party-distributed article bodies. In particular, the relationship between the coursework licence, the explicit ML/API restrictions, and the stripped article format has not been resolved. There is no documented historical API agreement or rights-holder authorization covering downstream training on the benchmark archive.

This is a project authorization decision, not a finding that every academic use is unlawful. Current website terms alone do not settle the legal status of copies originally collected years earlier. An applicable statutory research exception may be relevant, but jurisdiction, institutional eligibility, lawful access, and contractual circumstances have not been established. The user's timezone is not evidence of those facts. No exception has been assumed.

## What would resolve the blocker

Establish either applicable permission or an applicable statutory basis for this exact corpus and workflow. Written rights-holder permission and a university legal/research-office assessment are practical ways to document that basis; neither a bespoke licence nor formal legal-office approval is universally required if an exception already applies. A curator can supply an existing applicable permission or agreement, but a curator's unsupported assurance cannot establish rights they do not hold.

Describe the request concretely: the Guardian authorship benchmark distributed through Efstathios/guardian_authorship and its linked archive; 284 prepared article bodies, 13 authors; local, non-commercial university research; word TF-IDF feature fitting and Logistic Regression training/validation/test evaluation; stripped metadata; storage of coefficients, record-level predictions and aggregate figures. Ask separately whether reports, extracted words, models, or text may be shared and what attribution/retention conditions apply. Use the Guardian's licensing inquiry route linked from its FAQ; no request has been sent on the user's behalf.

Once a sufficient decision is documented, record its reference in the notebook before enabling its existing permission gate. Keep the predefined C candidates, validation-only selection, and Phase 2 splits unchanged.

## Execution consequence

Do not fit a corpus vocabulary/IDF or classifier, select hyperparameters from corpus validation scores, or generate real-data metrics and figures until that basis is established. Run the notebook with its gate disabled to verify loading, joins, text hashes, fixed split sizes, imports, and status exports. No real or simulated experimental performance is reported as a result of this review.

Raw Hugging Face file endpoints and the community page were unavailable through the browsing tool; the public rendered card and existing pinned local source files were inspected instead. A legacy syndication link returned 403; the FAQ's current Guardian-hosted Open Licence link was readable. No access restriction was bypassed. Phase 1/2 artifacts remain unchanged.

## Follow-up: statutory research basis

The user confirms that this is a local, academic, non-commercial university project. That establishes the stated purpose, but not the jurisdiction or lawful-access conditions of a particular exception. An unknown licence label is neither a prohibition nor permission.

The [UK Intellectual Property Office's official guidance, Text and data mining for non-commercial research](https://www.gov.uk/guidance/exceptions-to-copyright#text-and-data-mining-for-non-commercial-research), explains that researchers with lawful access can make copies for non-commercial computational analysis, and that contract terms preventing copying under this exception are unenforceable. Accordingly, publisher terms alone cannot rule out an applicable statutory exception. This route must be considered independently of an express corpus licence. The legislation endpoint for section 29A was not readable through the browsing tool; this summary relies on the official IPO guidance.

The [EU Copyright Directive 2019/790](https://eur-lex.europa.eu/eli/dir/2019/790/oj/eng), Articles 3, 4 and 7, also distinguishes scientific-research mining by eligible organizations from other mining. Application depends on the relevant national implementation, eligible activity and lawful access; Article 4 additionally permits rights reservation. Being a university student does not by itself establish which route applies.

Missing project facts are the country where copying/training will occur, the institution under whose research framework it occurs, and the basis for lawful access to these third-party-distributed copies. No applicable institutional agreement or exception assessment is present in the reviewed project documentation. Article availability without authentication records how the archive was obtained; it does not settle lawful access under every jurisdiction. The creator's original API access also does not automatically establish this project's position.

Decision after this follow-up: **lawful basis not established from the available facts**, rather than a determination that training is prohibited. Keep fitting disabled under the user's instruction pending resolution of those specific facts or applicable permission. Do not infer the relevant country from the user's timezone or the publisher's location.

## Subsequent execution decision

The user subsequently instructed completion of the technical run after acknowledging this uncertainty. The notebook was executed on that instruction, with the rights-holder permission flag still false and the execution instruction recorded separately. The historical review above remains unchanged as evidence of unresolved licensing; it is not a claim that permission was subsequently obtained.
