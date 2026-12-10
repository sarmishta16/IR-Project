"""Generate the bundled sample corpus: phishing campaigns with variants plus legitimate mail.

All brands, domains and people are fictional. The sample exists so the app and the
evaluation notebook run immediately; swap in the real public corpora for final results.
"""  # Module docstring

import random  # Deterministic random generation
import sys  # Path manipulation so the script runs from anywhere
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root folder
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.corpus import save_jsonl  # noqa: E402  Writer for JSON Lines
from phish_ir.mutate import mutate  # noqa: E402  Variant generator
from phish_ir.preprocess import Email, extract_urls  # noqa: E402  Record type and URL extractor

# Each campaign: (campaign id, sender, [hand written paraphrases as (subject, body)])
CAMPAIGNS = [
    ("c01_securepay_suspend", "SecurePay Support <service@securepay-alerts.com>", [
        ("Your SecurePay account has been suspended",
         "Dear Customer, We noticed unusual activity on your SecurePay account and it has been suspended. To restore access you must verify your information within 24 hours. Click the link below to verify your account: http://securepay-verify.com/login/restore.php If you do not verify immediately your account will be permanently closed. Thank you, SecurePay Security Team"),
        ("Action required: SecurePay access limited",
         "Hello, Our security system detected a suspicious login to your SecurePay profile, so access has been limited. Please confirm your identity within 24 hours at http://securepay-verify.com/login/restore.php to avoid permanent closure. SecurePay Security Team"),
    ]),
    ("c02_parcelxpress_fee", "ParcelXpress <noreply@parcelxpress-track.net>", [
        ("ParcelXpress: delivery attempt failed",
         "Hello, We attempted to deliver your package today but no one was available. A redelivery fee of $1.99 is required. Please pay the fee and schedule a new delivery here: http://parcelxpress-track.net/redeliver?id=88213 Your package will be returned to sender after 48 hours."),
        ("Your parcel is on hold",
         "Your ParcelXpress shipment is on hold because of an unpaid customs fee of $2.49. To release the parcel, complete the payment at http://parcelxpress-track.net/redeliver?id=55102 within 48 hours or it will be returned."),
    ]),
    ("c03_cloudvault_storage", "CloudVault <alerts@cloudvault-storage.co>", [
        ("Your CloudVault storage is full",
         "Hi, Your CloudVault storage is 100% full. Your photos and files will be deleted in 3 days. Upgrade now to keep your memories safe: http://cloudvault-storage.co/upgrade/offer Claim 50GB extra free today."),
        ("Final warning: files will be removed",
         "Your CloudVault plan has reached its limit and your files are scheduled for deletion. Keep your data by upgrading at http://cloudvault-storage.co/upgrade/offer today and receive 50GB free."),
    ]),
    ("c04_ceo_giftcard", "Michael Grant <m.grant.ceo@execmail-office.com>", [
        ("Quick favor",
         "Hi, Are you available? I need you to handle a quick task for me. I am in a meeting and cannot talk. I need to purchase 5 gift cards of $200 each for a client appreciation. Please buy them and send me the codes by email. I will reimburse you today. Michael"),
        ("Are you at your desk?",
         "I need a favor done discreetly. I am stuck in back to back meetings. Please pick up five $200 gift cards for some clients and email me photos of the codes. I will pay you back this afternoon. Thanks, Michael"),
    ]),
    ("c05_payroll_update", "HR Payroll <payroll@hr-portal-update.com>", [
        ("Payroll: update your direct deposit before Friday",
         "Dear Employee, Due to a payroll system upgrade, all staff must update direct deposit information before Friday to receive the next salary payment. Log in with your company credentials here: http://hr-portal-update.com/sso/payroll Failure to update will delay your paycheck. Human Resources"),
        ("Salary deposit verification required",
         "All employees must re-verify their bank details in the new payroll portal. Sign in using your work email and password at http://hr-portal-update.com/sso/payroll before Friday so your salary is not delayed. HR Department"),
    ]),
    ("c06_mailbox_quota", "IT Helpdesk <helpdesk@webmail-admin.info>", [
        ("Mailbox quota exceeded",
         "Your mailbox has exceeded the storage limit set by your administrator. You may not be able to send or receive new messages until you revalidate your mailbox. To revalidate click here: http://webmail-admin.info/owa/revalidate IT Helpdesk"),
        ("Email account will be deactivated",
         "Your email account is over its quota and will be deactivated within 24 hours. Revalidate your mailbox now to keep receiving mail: http://webmail-admin.info/owa/revalidate System Administrator"),
    ]),
    ("c07_taxrefund", "Revenue Refund Office <refunds@taxrefund-gov.online>", [
        ("You are eligible for a tax refund of $842.50",
         "After the last annual calculation of your fiscal activity we have determined that you are eligible to receive a tax refund of $842.50. Please submit the tax refund request and allow 5 business days to process it. Access the refund form here: http://taxrefund-gov.online/claim/form.html"),
        ("Tax refund notification",
         "Our records show an overpayment on your account. You are entitled to a refund of $613.20. Complete the claim form at http://taxrefund-gov.online/claim/form.html to receive your refund within 5 business days."),
    ]),
    ("c08_streamflix_billing", "StreamFlix <billing@streamflix-membership.com>", [
        ("Your StreamFlix membership is on hold",
         "Hi, We were unable to process your last payment, so your StreamFlix membership has been put on hold. Please update your payment details to continue enjoying your shows: http://streamflix-membership.com/account/billing We are here to help, The StreamFlix Team"),
        ("Payment declined: update your billing",
         "Your recent StreamFlix payment was declined by your bank. Update your card details within 48 hours at http://streamflix-membership.com/account/billing or your membership will be cancelled."),
    ]),
    ("c09_docusign_like", "E-Sign Service <documents@esign-docshare.com>", [
        ("Please review and sign: Contract_Agreement.pdf",
         "You have received a document to review and sign. Document: Contract_Agreement.pdf Sent by: Legal Department. Review the document here: http://esign-docshare.com/view/doc?token=a8f3 This link expires in 72 hours."),
        ("Document awaiting your signature",
         "A secure document has been shared with you for electronic signature. Open and sign the document at http://esign-docshare.com/view/doc?token=c71d before the link expires in 72 hours."),
    ]),
    ("c10_crypto_doubling", "CoinMax Rewards <promo@coinmax-bonus.xyz>", [
        ("Congratulations! You received 0.5 BTC",
         "Congratulations, your wallet was selected in our anniversary giveaway and you received 0.5 BTC. To withdraw your reward, connect your wallet and pay the small network fee at http://coinmax-bonus.xyz/claim Offer valid for 24 hours only."),
        ("Your crypto bonus is waiting",
         "You are one of 100 lucky winners of the CoinMax giveaway. Claim your 0.5 BTC bonus by connecting your wallet at http://coinmax-bonus.xyz/claim within 24 hours."),
    ]),
    ("c11_bank_otp", "MegaBank Alerts <alert@megabank-secure.top>", [
        ("MegaBank: new device sign in",
         "A new device signed in to your MegaBank online banking. If this was not you, cancel the request and secure your account by entering the one time passcode we sent at http://megabank-secure.top/secure/otp MegaBank Fraud Prevention"),
        ("Was this you? MegaBank security alert",
         "We blocked a sign in to your MegaBank account from an unknown device. To unblock your account, verify the one time passcode at http://megabank-secure.top/secure/otp immediately."),
    ]),
    ("c12_invoice_malware", "Accounts Payable <ap@invoices-billing.site>", [
        ("Overdue invoice #INV-20931",
         "Hello, Please find attached the overdue invoice INV-20931 for services rendered. Payment was due last week. Download the invoice here: http://invoices-billing.site/files/INV-20931.zip and process the payment today to avoid late fees. Regards, Accounts Payable"),
        ("Outstanding payment reminder",
         "This is a reminder that invoice INV-44120 remains unpaid. Download the invoice copy at http://invoices-billing.site/files/INV-44120.zip and arrange payment to avoid a late fee. Accounts Payable"),
    ]),
    ("c13_student_portal", "University IT <it-support@campus-portal-login.live>", [
        ("Student email migration: action required",
         "Dear Student, The university is migrating all student email accounts to a new server. To avoid losing access to your email and course portal, log in with your student ID and password at http://campus-portal-login.live/migrate before the end of the week. University IT Services"),
        ("Your student account will expire",
         "Your student account is scheduled to expire due to inactivity. Sign in with your university credentials at http://campus-portal-login.live/migrate to keep access to email and courses."),
    ]),
    ("c14_lottery", "International Lottery Board <claims@intl-lottery-board.click>", [
        ("Winning notification: $1,500,000",
         "We are pleased to inform you that your email address won $1,500,000 in the International Email Lottery draw. To claim your prize, contact our claims agent with your full name, address and phone number. A processing fee is required to release the funds. Claims Department"),
        ("Unclaimed prize in your name",
         "Your email was selected as a winner of $1,500,000 in our international draw. Send your full name, phone number and address to the claims agent and pay the release fee to receive your funds."),
    ]),
    ("c15_northtrust_verify", "NorthTrust Credit Union <security@northtrust-cu-verify.com>", [
        ("NorthTrust: your account access is restricted",
         "Dear Member, We detected unusual activity on your NorthTrust Credit Union account and access has been restricted for your protection. Please verify your identity and update your security questions at http://northtrust-cu-verify.com/member/verify to restore full access. NorthTrust Member Services"),
        ("Important security update for members",
         "As part of our ongoing security upgrade, all members must confirm their online banking details. Sign in at http://northtrust-cu-verify.com/member/verify within 48 hours to avoid interruption of service."),
    ]),
    ("c16_shopnow_locked", "ShopNow <account-update@shopnow-orders.info>", [
        ("Your ShopNow account has been locked",
         "Hello, We locked your ShopNow account because we could not verify the payment method on your recent order. Please update your billing information here: http://shopnow-orders.info/acct/unlock Orders will be cancelled until your account is verified."),
        ("Order cancelled: payment verification needed",
         "Your recent ShopNow order could not be processed. Verify your card details at http://shopnow-orders.info/acct/unlock to unlock your account and restore your orders."),
    ]),
    ("c17_voicemail", "Voice Mail System <voicemail@pbx-notify.site>", [
        ("You have a new voicemail (0:42)",
         "You received a new voice message from +1 212 555 0198. Duration 0:42. Listen to the message by signing in with your work account: http://pbx-notify.site/vm/play?msg=7781"),
        ("Missed call: voice message waiting",
         "A caller left you a voice message. To play the recording, log in with your company email and password at http://pbx-notify.site/vm/play?msg=1290"),
    ]),
    ("c18_photogram_copyright", "PhotoGram Copyright Team <copyright@photogram-appeal.online>", [
        ("Copyright infringement on your PhotoGram account",
         "Your PhotoGram account has been reported for copyright infringement. If you believe this is a mistake, submit an appeal within 24 hours at http://photogram-appeal.online/appeal/form or your account will be deleted."),
        ("Final notice: appeal required",
         "We received a copyright complaint about a post on your PhotoGram profile. Fill out the appeal form at http://photogram-appeal.online/appeal/form within 24 hours to prevent permanent removal of your account."),
    ]),
]

# Legitimate email templates; several deliberately look like phish topics (password reset, invoice) as hard negatives
HAM = [
    ("Team meeting moved to Thursday", "Hi all, the weekly sync is moved to Thursday at 2pm in room 4B. Agenda: sprint review and planning. Thanks, Dana", "Dana Ruiz <dana.ruiz@acme-corp.com>"),
    ("Lecture slides for week {n}", "Hello class, the slides for week {n} on inverted indexes and BM25 are now posted on the course page. Office hours are Tuesday 3 to 5pm. Prof. Lee", "Prof. Lee <lee@university.edu>"),
    ("Your password was changed", "This confirms the password for your account was changed on Monday. If you made this change, no action is needed. You can review recent activity in your account settings from the app.", "Accounts <no-reply@acme-corp.com>"),
    ("Invoice {n} from Bright Office Supplies", "Thank you for your order. Invoice {n} for $214.50 is available in your supplier dashboard. Payment terms are net 30. Contact billing with any questions.", "Billing <billing@brightoffice.com>"),
    ("Lunch on Friday?", "Hey! Want to grab lunch on Friday near campus? There is a new ramen place on 3rd street. Let me know. Ravi", "Ravi Menon <ravi.menon@gmail.com>"),
    ("Your order has shipped", "Good news, your order of 2 items has shipped and should arrive by Wednesday. You can follow the tracking information in your order history.", "Shop Orders <orders@bookhaven.com>"),
    ("Club meeting: CTF practice night", "Hi members, this week's cybersecurity club meeting is a CTF practice night on Wednesday at 6pm. Bring your laptop. Pizza provided.", "Cyber Club <cyberclub@university.edu>"),
    ("Monthly newsletter: November", "In this issue: new library hours, the research symposium schedule, and tips for finals week. Read the full newsletter on the student portal.", "Student Life <news@university.edu>"),
    ("Re: project proposal feedback", "Thanks for sending the proposal. The formalization of the retrieval task looks good. Please add an evaluation plan with MAP and nDCG and a baseline. Best, Prof. Lee", "Prof. Lee <lee@university.edu>"),
    ("Flight confirmation {n}", "Your flight booking {n} is confirmed. Departure Friday 7:45am. Check in opens 24 hours before departure in the airline app.", "SkyWays <bookings@skyways-air.com>"),
    ("Quarterly security awareness training", "Reminder: all staff must complete the quarterly security awareness module in the learning portal by the end of the month. The course takes about 20 minutes.", "Security Team <security@acme-corp.com>"),
    ("Dinner this weekend", "Mom and Dad are visiting this weekend. Dinner on Saturday at 7? I will book the Indian place you liked.", "Anita <anita.k@yahoo.com>"),
    ("Pull request #{n} approved", "Your pull request #{n} 'add BM25 scoring' was approved by two reviewers and is ready to merge.", "CodeHub <notifications@codehub.dev>"),
    ("Gym membership renewal", "Your annual gym membership renews next month. No action is needed if you would like to continue. Visit the front desk to make changes.", "FitLife Gym <members@fitlife.com>"),
    ("Assignment {n} graded", "Your submission for assignment {n} has been graded. You can view comments and your score in the course portal.", "Course Portal <noreply@university.edu>"),
    ("New sign in to your account", "We noticed a new sign in to your account from Chrome on Mac in New York. If this was you, you can ignore this message. If not, open the app and review your security settings.", "Security <no-reply@codehub.dev>"),
    ("Your statement is ready", "Your monthly credit card statement is now available. Sign in to the official mobile app to view it. We will never ask for your password by email.", "MegaBank Statements <statements@megabank.com>"),
    ("Package delivered", "Your package was delivered today at 2:14pm and left at the front door. Thank you for shopping with us.", "Shop Orders <orders@bookhaven.com>"),
    ("Payment received, thank you", "We received your payment of $45.00 for your phone bill. Your next bill will be available on the 1st of the month.", "TelcoOne Billing <billing@telcoone.com>"),
    ("Reminder: update your emergency contact", "HR reminder: please review your emergency contact details in Workday during open enrollment. No action is needed if nothing has changed.", "HR Team <hr@acme-corp.com>"),
    ("Storage almost full on your laptop backup", "Your laptop backup is using 92% of your plan. You can manage backups from the desktop app settings. No action is required.", "BackupBox <support@backupbox.com>"),
    ("Coffee chat next week", "Hi, it was great meeting you at the career fair. Would you be open to a 20 minute coffee chat next week to talk about security roles on our team?", "Jordan Blake <jordan.blake@finserve.com>"),
]


def build(seed: int = 7) -> list:  # Build the full sample corpus
    rng = random.Random(seed)  # Deterministic generator
    emails = []  # Output list
    for cid, sender, paraphrases in CAMPAIGNS:  # Every phishing campaign
        for p, (subject, body) in enumerate(paraphrases):  # Every hand written paraphrase
            base = Email(doc_id=f"{cid}_p{p}", subject=subject, body=body, sender=sender, label="phish",  # Base email
                         source="sample", campaign_id=cid, urls=extract_urls(body))  # Ground truth campaign
            emails.append(base)  # Keep the paraphrase itself
            for v, strength in enumerate(["light", "medium", "heavy"]):  # Three mutated waves per paraphrase
                emails.append(mutate(base, strength=strength, seed=rng.randint(0, 10 ** 6),  # Mutated variant
                                     new_id=f"{cid}_p{p}_v{v}"))  # Stable id
    for h, (subject, body, sender) in enumerate(HAM):  # Every legitimate template
        for r in range(4):  # Four instances each with different numbers
            n = rng.randint(100, 9999)  # Filler number
            emails.append(Email(doc_id=f"ham_{h:02d}_{r}", subject=subject.format(n=n), body=body.format(n=n),  # Ham email
                                sender=sender, label="ham", source="sample",  # Metadata
                                campaign_id=f"ham_{h:02d}", urls=extract_urls(body)))  # Each template is its own cluster
    rng.shuffle(emails)  # Mix phish and ham
    return emails  # Full corpus


if __name__ == "__main__":  # Run as a script
    corpus = build()  # Generate the emails
    out = ROOT / "data" / "sample" / "emails.jsonl"  # Output file
    save_jsonl(corpus, out)  # Write them
    n_phish = sum(e.label == "phish" for e in corpus)  # Count phish
    print(f"Wrote {len(corpus)} emails ({n_phish} phish, {len(corpus) - n_phish} ham) to {out}")  # Summary
