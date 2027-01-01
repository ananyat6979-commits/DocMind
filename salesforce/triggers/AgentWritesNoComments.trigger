/**
 * Salesforce lets everybody who can read a case comment on it, and the customer may see such a comment.
 * So the agent's account is stopped here.
 */
trigger AgentWritesNoComments on CaseComment (before insert, before update) {
    if (FeatureManagement.checkPermission('DocMind_agent')) {
        for (CaseComment comment : Trigger.new) {
            comment.addError('The agent cannot write to customers. It leaves a draft, and a person approves it.');
        }
    }
}
