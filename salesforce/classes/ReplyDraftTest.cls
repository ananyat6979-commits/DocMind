/** What must hold inside Salesforce, whatever the agent outside of it does. Nothing of this stays in the account. */
@IsTest
private class ReplyDraftTest {
    private static final User AGENT = new User(Id = [
        SELECT AssigneeId FROM PermissionSetAssignment WHERE PermissionSet.Name = 'DocMind_agent' LIMIT 1].AssigneeId);

    private static Reply_Draft__c leaveDraft(String status) {
        Case question = new Case(Subject = 'Test', Description = 'How do I block time?', Status = 'New');
        insert question;
        Reply_Draft__c draft = new Reply_Draft__c(Case__c = question.Id, Reference__c = question.Id, Status__c = status,
            Message__c = question.Description, Reply__c = 'Open the calendar.', First_Version__c = 'Open the calendar.');
        System.runAs(AGENT) {
            insert draft;
        }
        Test.setCreatedDate(draft.Id, System.now().addMinutes(-5));
        return draft;
    }

    private static Reply_Draft__c approve(Reply_Draft__c draft) {
        update new Reply_Draft__c(Id = draft.Id, Status__c = 'Approved');
        return [SELECT Status__c, Sent_At__c, Case__r.Status FROM Reply_Draft__c WHERE Id = :draft.Id];
    }

    @IsTest
    static void theCustomerGetsWhatAPersonApproved() {
        Reply_Draft__c draft = leaveDraft('Waiting');
        Assert.areEqual(0, [SELECT COUNT() FROM CaseComment WHERE ParentId = :draft.Case__c]);
        Reply_Draft__c after = approve(draft);
        List<CaseComment> sent = [SELECT CommentBody, IsPublished FROM CaseComment WHERE ParentId = :draft.Case__c];
        Assert.areEqual(1, sent.size());
        Assert.areEqual('Open the calendar.', sent[0].CommentBody);
        Assert.isTrue(sent[0].IsPublished);
        Assert.areEqual('Sent', after.Status__c);
        Assert.isNotNull(after.Sent_At__c);
        Assert.areEqual('Working', after.Case__r.Status);
        try {
            approve(draft);
            Assert.fail('The same reply was sent twice.');
        } catch (DmlException refused) {
            Assert.isTrue(refused.getMessage().contains('sent already'), refused.getMessage());
        }
    }

    @IsTest
    static void nothingIsSentWhenTheCaseWentOn() {
        Reply_Draft__c draft = leaveDraft('Waiting');
        insert new CaseComment(ParentId = draft.Case__c, CommentBody = 'Never mind, I found it.');
        Assert.areEqual('Out of date', approve(draft).Status__c);
        Assert.areEqual(1, [SELECT COUNT() FROM CaseComment WHERE ParentId = :draft.Case__c]);
    }

    @IsTest
    static void theAgentCannotWriteToACustomer() {
        Reply_Draft__c draft = leaveDraft('Waiting');
        System.runAs(AGENT) {
            try {
                insert new CaseComment(ParentId = draft.Case__c, CommentBody = 'Hello', IsPublished = true);
                Assert.fail('The agent wrote to a customer.');
            } catch (DmlException refused) {
                Assert.isTrue(refused.getMessage().contains('cannot write to customers'), refused.getMessage());
            }
        }
    }

    @IsTest
    static void theAgentCannotApprove() {
        try {
            leaveDraft('Approved');
            Assert.fail('The agent approved its own draft.');
        } catch (DmlException refused) {
            Assert.isTrue(refused.getMessage().contains('wait for a person'), refused.getMessage());
        }
    }
}
