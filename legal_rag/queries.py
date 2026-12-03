"""Plain-question query version, one per CUAD clause type (written before any results were seen).

Each one is a short natural question that restates CUAD's "Details:" text. They are not tuned.
"""

PLAIN = {
    "Affiliate License-Licensee": "Does the license also extend to the licensee's affiliates?",
    "Affiliate License-Licensor": "Does the license include intellectual property owned by the licensor's affiliates?",
    "Agreement Date": "What date was this agreement made and entered into?",
    "Anti-Assignment": "Can a party assign this agreement without the other party's consent?",
    "Audit Rights": "Does a party have the right to audit the other party's books and records?",
    "Cap On Liability": "Is there a limit on the amount of damages a party can be liable for?",
    "Change Of Control": "What happens if a party undergoes a change of control, merger or acquisition?",
    "Competitive Restriction Exception": "What exceptions apply to the non-compete or exclusivity restrictions?",
    "Covenant Not To Sue": "Is a party prohibited from challenging the other party's intellectual property or bringing claims against it?",
    "Document Name": "What is the title of this agreement?",
    "Effective Date": "On what date does this agreement become effective?",
    "Exclusivity": "Is either party bound by an exclusive dealing arrangement?",
    "Expiration Date": "When does the initial term of this agreement expire?",
    "Governing Law": "Which state's or country's laws govern this agreement?",
    "Insurance": "What insurance coverage must a party maintain?",
    "Ip Ownership Assignment": "Who owns intellectual property created under this agreement, and is it assigned to the other party?",
    "Irrevocable Or Perpetual License": "Is any license granted irrevocable or perpetual?",
    "Joint Ip Ownership": "Do the parties jointly own any intellectual property?",
    "License Grant": "What license does one party grant to the other?",
    "Liquidated Damages": "Are there liquidated damages or a termination fee?",
    "Minimum Commitment": "Is there a minimum purchase or order quantity a party must meet?",
    "Most Favored Nation": "Is a party entitled to terms at least as favorable as those given to any third party?",
    "No-Solicit Of Customers": "Is a party prohibited from soliciting the other party's customers?",
    "No-Solicit Of Employees": "Is a party prohibited from soliciting or hiring the other party's employees?",
    "Non-Compete": "Is a party restricted from competing with the other party?",
    "Non-Disparagement": "Is a party prohibited from disparaging the other party?",
    "Non-Transferable License": "Is the license non-transferable or non-assignable?",
    "Notice Period To Terminate Renewal": "How much notice is required to prevent the agreement from renewing?",
    "Parties": "Who are the parties to this agreement?",
    "Post-Termination Services": "What obligations continue after the agreement is terminated or expires?",
    "Price Restrictions": "Are there restrictions on raising or lowering prices?",
    "Renewal Term": "Does the agreement renew automatically, and for how long?",
    "Revenue/Profit Sharing": "Does one party share revenue, profits or royalties with the other?",
    "Rofr/Rofo/Rofn": "Does a party have a right of first refusal, first offer or first negotiation?",
    "Source Code Escrow": "Must source code be deposited in escrow?",
    "Termination For Convenience": "Can a party terminate this agreement without cause by giving notice?",
    "Third Party Beneficiary": "Are there any third-party beneficiaries of this agreement?",
    "Uncapped Liability": "Is any liability excluded from the limitation of liability or left unlimited?",
    "Unlimited/All-You-Can-Eat-License": "Is there an unlimited, enterprise-wide or all-you-can-eat license?",
    "Volume Restriction": "Are there fees or consent requirements if usage exceeds a certain volume?",
    "Warranty Duration": "How long does the warranty last?",
}

# Selection rule, fixed before running. Each clause type gets the version with the higher dev
# recall@5. On a tie, or when the clause type has fewer than 10 dev pairs, it gets the version
# with the higher overall dev recall@5. Test is never used for this choice.
MIN_N_PER_CLAUSE = 10
