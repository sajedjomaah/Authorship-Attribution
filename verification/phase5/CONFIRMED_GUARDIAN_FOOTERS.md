# Confirmed Guardian author-identifying footers ? Phase5 pause

The targeted Phase5review confirms source/footer author identities in two prepared inputs. This is stronger evidence than the prior Phase3/4description of possible ordinary references. That earlier characterization was incorrect. A terminal signature and an explicitly named source/promotion footer are not merely an unrelated quoted name or a URL.

|Record ID|Confirmed evidence|Guardian A role|Guardian B role|
|---|---|---|---|
|Guardian/Guardian_original/UK/peterpreston/007.txt|Standalone full-author signature immediately after a line-break tag,at end of article|Validation|Validation|
|Guardian/Guardian_original/World/nickcohen/004.txt|Explicit named More-from source/promotion footer with bold author name|Training|Test|

The JSON companion records exact author-name offsets,document lengths and unchanged clean-text hashes. No article body is redistributed in this report. Both names match their document's target author label.

## What is established

- The terminal PeterPreston signature is the final lexical content of its prepared article,not an ordinary quotation.
- The NickCohen footer explicitly names the author as a source/promotion reference.
- These documents were retained in the frozen284article pool and their original manifests.
- The NickCohen article is classified correctly by the three saved GuardianBbaseline predictions. This does not establish that the names caused those predictions.

## What is not established

We have not measured model reliance on these cues or changes in accuracy,macro-F1,Cselection or neural checkpoints after removal. Stylometric features do not directly encode the author-name string but can still react to footer structure,length/case/punctuation. This finding does not prove all Guardian results are invalid or that Reuters is affected.

The prior findings and all official metrics remain unchanged as measurements on their original inputs. Their interpretation now needs this confirmed input-quality limitation. A corrected-data performance claim would require separately authorized work;no correction or reevaluation has occurred.

## Why execution is paused

Phase5sections9and18require reporting a confirmed methodological defect before publication,and prohibit changing official data/results without approval. I paused affected notebook/scientific reproduction and publication preparation. The already-started full filesystem inventory and clean dependency installation are independent technical preparation;their actual status is recorded separately. No new official training or scientific experiments were started.

## Concrete decision options

1. Continue technical verification of the original protected benchmark,while prominently documenting the confirmed author-identifying footers and leaving every official input,result and presentation unchanged pending review.
2. Authorize a separately versioned cleanup and matched reevaluation protocol. Preserve the original pool/manifests/results. Proposed cleanup would address only reviewed source/footer regions with per-record before/after hashes and the same IDs,authors and split assignments. Because training/validation inputs are affected,do not imply that test-only inference demonstrates an equivalent corrected training experiment. Any refitting,checkpoint reselection or revised scientific result needs explicit approval and a separate output namespace.

The user decision must precede the affected next steps. There is no GitHub push or submissionZIP.
