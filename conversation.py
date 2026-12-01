"""Local, rule-based conversation layer. No network calls or mutations."""
import re


def respond(message, customer_id, state, backend):
    state = dict(state or {})
    text = message.strip().lower()
    orders = backend.get_orders_by_customer(customer_id)
    tickets = backend.get_tickets_by_customer(customer_id)
    om = {str(o['order_id']): o for o in orders}
    tm = {str(t['ticket_id']).upper(): t for t in tickets}
    order_ids = re.findall(r'(?<![\w-])\d{5,}(?![\w-])', message)
    ticket_ids = re.findall(r'\bUE-\d+\b', message, re.I)
    oid = order_ids[0] if order_ids else None
    tid = ticket_ids[0].upper() if ticket_ids else None
    def finish(response, intent, choices=()):
        return {'response': response, 'intent': intent, 'sources': [], 'suggestions': list(choices)}, state
    def pick_order():
        state['pending'] = 'missing_order'
        return finish('I’m sorry your order hasn’t arrived. Which order are you having trouble with? I can also help you preview a handoff to support.', 'clarification_needed', [(f"#{k} · {o.get('restaurant', 'Order')}", k) for k,o in om.items()])
    def pick_ticket(action):
        state['pending'] = action
        return finish('Which support ticket should we look at?', 'clarification_needed', [(k, k) for k in tm])
    missing = bool(re.search(r'never arrived|not arrived|hasn.t arrived|didn.t arrive|not delivered|not received|haven.t received|missing order|order (?:is )?missing|order.*never (?:came|arrived)|didn.t (?:get|receive) my order', text)) and 'missing items' not in text
    human = bool(re.search(r'\b(?:agent|human|specialist|service team|support team|customer service|contact support|representative|handoff)\b', text))
    lookup = bool(re.search(r'\b(?:ticket|case)\b', text))
    yes = bool(re.fullmatch(r'(?:yes(?:,? please)?|sure|please do|go ahead|okay|ok)[.! ]*', text))
    no = bool(re.fullmatch(r'(?:no(?:,? thanks)?|not now|cancel)[.! ]*', text))
    pending = state.get('pending')
    if tid and tid not in tm:
        return finish('I couldn’t find that ticket in your account. Please check the ID or choose one of your tickets.', 'clarification_needed', [(k,k) for k in tm])
    if oid and oid not in om and not tid:
        return finish('I couldn’t find that order in your account. Please check the order ID.', 'clarification_needed', [(k,k) for k in om])
    if no and pending:
        state.pop('pending', None)
        return finish('No problem. Is there anything else I can help you with?', 'followup')
    if missing or (pending == 'missing_order' and oid and not lookup):
        if missing:
            state['issue'] = 'Order not received'
            state['wants_support'] = human
            state.pop('ticket_id', None)
            state.pop('order_id', None)
        if not oid:
            return pick_order()
        state.update(order_id=oid, pending='confirm_handoff', issue='Order not received')
        return finish(f"Thanks, I found order **#{oid}** from {om[oid].get('restaurant', 'your restaurant')}.\n\nI’ve noted that you haven’t received it. I’ll treat this as your current concern rather than assume a previous issue is the same.\n\nWould you like to preview what I’d share with a support specialist?", 'report_delivery_problem', [('Preview support handoff','Yes, please'),('Not now','No, thanks')])
    if (yes and pending == 'confirm_handoff') or (human and not lookup and not oid and not tid and (state.get('order_id') or state.get('ticket_id'))):
        state.pop('pending', None)
        if state.get('ticket_id') in tm:
            t = tm[state['ticket_id']]
            summary = f"Ticket: **{state['ticket_id']}**  \nStatus: {t.get('status', 'Unknown')}  \nRequest: Review with a support specialist"
        elif state.get('order_id') in om:
            summary = f"Order: **#{state['order_id']}**  \nIssue: {state.get('issue', 'Order assistance')}  \nRequest: Customer support review"
        else:
            return pick_order()
        return finish('Of course. Here’s a summary so you wouldn’t have to repeat yourself.\n\n**Handoff preview**\n\n'+summary+'\n\n*Preview only — no message was sent.*', 'contact_support')
    if lookup or tid or (pending in ('lookup_ticket','ticket_handoff') and tid):
        action = 'ticket_handoff' if human or pending == 'ticket_handoff' else 'lookup_ticket'
        if not tid:
            tid = state.get('ticket_id') if human else None
        if not tid or tid not in tm:
            return pick_ticket(action)
        t = tm[tid]
        state.update(ticket_id=tid, pending='confirm_handoff')
        state.pop('order_id',None)
        if action == 'ticket_handoff':
            return finish(f"Here’s what I’d pass to a support specialist for **{tid}**:\n\n**Status:** {t.get('status','Unknown')}  \n**Issue:** {t.get('ticket_type','Support request')}\n\n*Handoff preview — no message was sent.*", 'contact_support')
        return finish(f"I found **{tid}** for you.\n\n**Status:** {t.get('status','Unknown')}  \n**Issue:** {t.get('ticket_type','Support request')}\n\nWould you like to preview a handoff to a support specialist?", 'lookup_ticket', [('Preview support handoff','Yes, please'),('Not now','No, thanks')])
    # Preserve existing demo functionality (tracking, refunds, driver contact, etc.).
    state.pop('pending', None)
    result, fallback_pending = backend.process_message(message, customer_id, state.get('fallback_pending'))
    state['fallback_pending'] = fallback_pending
    return result, state
