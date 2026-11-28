# Erratum to the sealed hypotheses (written Nov 27 2026, 18:13 UTC)

The sealed file `notes/hypotheses.md` (sha256 a109f832..., sealed 18:08:58 UTC) stays exactly as it was sealed. This note records one inconsistency in it, found while writing the analysis code, and fixes how the analysis reads it.

**When this was written.** No Memory existed yet, so no MeMo answer had been scored. The only scored runs were the 14 systems that need no GPU. Two of them, `direct-haiku` and `direct-sonnet`, also enter H5b.

**H5b.** The claim is "The Memory adds less to Sonnet than to the main Executive". The measure is (`memo-main-sonnet` minus `direct-sonnet`) minus (`memo-main-haiku` minus `direct-haiku`), which is Sonnet's gain minus Haiku's gain. If the claim holds, this measure is below 0. But the sealed rule says "interval above 0", which is the opposite of the claim. The approved plan words the rule without a sign: "the difference-in-differences CI excludes 0; otherwise unresolved".

**How the analysis reads it:**
- **met:** the interval sits below 0 (the Memory adds less to Sonnet, as claimed);
- **not met:** the interval sits above 0 (it adds more to Sonnet);
- **unresolved:** the interval spans 0.

This follows the claim and the plan. All the other hypotheses were rechecked for sign: in each, the measure points the way the claim reads.
