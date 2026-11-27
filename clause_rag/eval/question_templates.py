"""Natural-language rewrites of the 41 CUAD categories.

CUAD's lawyer-annotated answer spans stay as gold; only the PHRASING is
rewritten, from the templated instruction
    'Highlight the parts (if any) ... related to "X" ... Details: ...'
into a natural question. One rewrite per category => no per-item hand-labeling
and no selection bias.
"""

SINGLE_TEMPLATES = {
    "Document Name": "What is the name or title of this contract?",
    "Parties": "Who are the parties to this agreement?",
    "Agreement Date": "What is the date of this agreement?",
    "Effective Date": "What is the effective date of this agreement?",
    "Expiration Date": "When does this agreement expire or end?",
    "Renewal Term": "What are the renewal terms of this agreement?",
    "Notice Period To Terminate Renewal":
        "How much notice is required to terminate the renewal?",
    "Governing Law": "Which state or country's law governs this agreement?",
    "Most Favored Nation": "Is there a most favored nation clause in this contract?",
    "Non-Compete": "Does this contract restrict a party from competing with the other?",
    "Exclusivity": "Is there an exclusivity arrangement in this agreement?",
    "No-Solicit Of Customers":
        "Are there restrictions on soliciting the other party's customers?",
    "Competitive Restriction Exception":
        "Are there any exceptions to the competitive restrictions?",
    "No-Solicit Of Employees":
        "Are there restrictions on soliciting the other party's employees?",
    "Non-Disparagement": "Is there a non-disparagement obligation in this contract?",
    "Termination For Convenience":
        "Can a party terminate this contract for convenience, without cause?",
    "Rofr/Rofo/Rofn":
        "Is there a right of first refusal, first offer, or first negotiation?",
    "Change Of Control": "Does the contract address a change of control of a party?",
    "Anti-Assignment": "Are there restrictions on assigning this agreement?",
    "Revenue/Profit Sharing": "Are there revenue or profit sharing terms in this contract?",
    "Price Restrictions": "Are there any price restrictions in this agreement?",
    "Minimum Commitment": "Is there a minimum purchase or commitment obligation?",
    "Volume Restriction": "Are there volume restrictions in this agreement?",
    "Ip Ownership Assignment":
        "Who owns the intellectual property created under this agreement?",
    "Joint Ip Ownership": "Is there joint ownership of intellectual property?",
    "License Grant": "Does this agreement grant a license?",
    "Non-Transferable License": "Is the license granted non-transferable?",
    "Affiliate License-Licensor": "Does the license extend to the licensor's affiliates?",
    "Affiliate License-Licensee": "Does the license extend to the licensee's affiliates?",
    "Unlimited/All-You-Can-Eat-License":
        "Is there an unlimited or all-you-can-eat license?",
    "Irrevocable Or Perpetual License": "Is the license irrevocable or perpetual?",
    "Source Code Escrow": "Is there a source code escrow arrangement?",
    "Post-Termination Services": "What services continue after termination?",
    "Audit Rights": "Does a party have audit or inspection rights?",
    "Uncapped Liability": "Is any liability uncapped under this agreement?",
    "Cap On Liability": "Is there a cap on liability in this agreement?",
    "Liquidated Damages": "Are there liquidated damages provisions in this contract?",
    "Warranty Duration": "What is the duration of any warranty in this agreement?",
    "Insurance": "Are there insurance requirements in this agreement?",
    "Covenant Not To Sue": "Is there a covenant not to sue in this contract?",
    "Third Party Beneficiary": "Are there any third party beneficiaries to this agreement?",
}

CROSS_TEMPLATES = {
    "Non-Compete": "Which contracts contain a non-compete clause?",
    "Exclusivity": "Find agreements that include an exclusivity provision.",
    "Cap On Liability": "Which contracts have a cap on liability?",
    "Insurance": "Which agreements require insurance to be maintained?",
    "Audit Rights": "Find contracts that grant audit or inspection rights.",
    "Change Of Control": "Which contracts have a change of control provision?",
    "Anti-Assignment": "Find agreements with restrictions on assignment.",
    "Minimum Commitment": "Which contracts include a minimum commitment obligation?",
    "License Grant": "Which agreements grant a license?",
    "Revenue/Profit Sharing": "Find contracts with revenue or profit sharing terms.",
    "Most Favored Nation": "Which contracts include a most favored nation clause?",
    "Liquidated Damages": "Find contracts with liquidated damages provisions.",
    "Source Code Escrow": "Which agreements include a source code escrow?",
    "Post-Termination Services": "Which contracts have post-termination services obligations?",
    "Irrevocable Or Perpetual License":
        "Find contracts that grant an irrevocable or perpetual license.",
}
