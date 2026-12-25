(() => {
  const form = document.getElementById('predictForm');
  if (!form) return;

  const submitButton = document.getElementById('predictBtn');
  const buttonText = submitButton?.querySelector('.btn-text');
  const spinner = submitButton?.querySelector('.spinner-border');
  const overlay = document.getElementById('predictionOverlay');
  const summary = document.getElementById('validationSummary');
  const creditError = document.getElementById('creditHistoryError');
  const loadSampleBtn = document.getElementById('loadSampleBtn');

  const fields = {
    ApplicantName: document.getElementById('ApplicantName'),
    EmailAddress: document.getElementById('EmailAddress'),
    PhoneNumber: document.getElementById('PhoneNumber'),
    Age: document.getElementById('Age'),
    Gender: document.getElementById('Gender'),
    Married: document.getElementById('Married'),
    ApplicantIncome: document.getElementById('ApplicantIncome'),
    CoapplicantIncome: document.getElementById('CoapplicantIncome'),
    LoanAmount: document.getElementById('LoanAmount'),
    Loan_Amount_Term: document.getElementById('Loan_Amount_Term'),
    Education: document.getElementById('Education'),
    Self_Employed: document.getElementById('Self_Employed'),
    Dependents: document.getElementById('Dependents'),
    Property_Area: document.getElementById('Property_Area'),
    confirmationCheck: document.getElementById('confirmationCheck'),
  };

  const creditRadios = Array.from(form.querySelectorAll('input[name="Credit_History"]'));

  // Live financial preview elements
  const prevTotalIncome = document.getElementById('prevTotalIncome');
  const prevLoanPrincipal = document.getElementById('prevLoanPrincipal');
  const prevLti = document.getElementById('prevLti');
  const prevEmi = document.getElementById('prevEmi');
  const prevEmiPct = document.getElementById('prevEmiPct');

  const fmt = (n) => Number.isFinite(n) ? n.toLocaleString(undefined, { maximumFractionDigits: 0 }) : '—';

  const updatePreview = () => {
    const appInc = parseFloat(fields.ApplicantIncome?.value || '');
    const coInc = parseFloat(fields.CoapplicantIncome?.value || '0');
    const loanK = parseFloat(fields.LoanAmount?.value || '');
    const term = parseFloat(fields.Loan_Amount_Term?.value || '');

    const totalInc = (Number.isFinite(appInc) ? appInc : 0) + (Number.isFinite(coInc) ? coInc : 0);
    const principal = Number.isFinite(loanK) && loanK > 0 ? loanK * 1000 : NaN;

    if (prevTotalIncome) prevTotalIncome.textContent = totalInc > 0 ? fmt(totalInc) : '—';
    if (prevLoanPrincipal) prevLoanPrincipal.textContent = Number.isFinite(principal) ? fmt(principal) : '—';

    if (prevLti) {
      prevLti.textContent = (Number.isFinite(principal) && totalInc > 0)
        ? `${(principal / (totalInc * 12)).toFixed(2)}x`
        : '—';
    }

    if (Number.isFinite(principal) && Number.isFinite(term) && term > 0) {
      const r = 0.095 / 12;
      const factor = Math.pow(1 + r, term);
      const emi = principal * r * factor / (factor - 1);
      if (prevEmi) prevEmi.textContent = fmt(emi);
      if (prevEmiPct) {
        if (totalInc > 0) {
          const pct = (emi / totalInc) * 100;
          prevEmiPct.textContent = `${pct.toFixed(1)}%`;
          prevEmiPct.className = `mono ${pct > 50 ? 'text-danger' : (pct > 35 ? 'text-warning' : 'text-success')}`;
        } else {
          prevEmiPct.textContent = '—';
          prevEmiPct.className = 'mono';
        }
      }
    } else {
      if (prevEmi) prevEmi.textContent = '—';
      if (prevEmiPct) {
        prevEmiPct.textContent = '—';
        prevEmiPct.className = 'mono';
      }
    }
  };

  const setValidity = (el, ok, msg) => {
    if (!el) return true;
    el.classList.toggle('is-invalid', !ok);
    el.classList.toggle('is-valid', ok && el.value.trim() !== '');
    const fb = el.parentElement?.querySelector('.invalid-feedback');
    if (fb && msg && !ok) fb.textContent = msg;
    return ok;
  };

  const validateOptionalEmail = () => {
    const val = (fields.EmailAddress?.value || '').trim();
    if (!val) {
      fields.EmailAddress?.classList.remove('is-invalid', 'is-valid');
      return true;
    }
    return setValidity(fields.EmailAddress, /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(val), 'Enter a valid email address.');
  };

  const validateOptionalPhone = () => {
    const val = (fields.PhoneNumber?.value || '').trim();
    if (!val) {
      fields.PhoneNumber?.classList.remove('is-invalid', 'is-valid');
      return true;
    }
    return setValidity(fields.PhoneNumber, /^\d{10}$/.test(val), 'Enter a valid 10-digit phone number.');
  };

  const validateOptionalAge = () => {
    const val = (fields.Age?.value || '').trim();
    if (!val) {
      fields.Age?.classList.remove('is-invalid', 'is-valid');
      return true;
    }
    const n = Number(val);
    return setValidity(fields.Age, Number.isInteger(n) && n >= 18 && n <= 80, 'Age must be between 18 and 80.');
  };

  const validateNumber = (el, min, strict, msg) => {
    const val = (el?.value || '').trim();
    if (!val) return setValidity(el, false, msg);
    const n = Number(val);
    const ok = Number.isFinite(n) && (strict ? n > min : n >= min);
    return setValidity(el, ok, msg);
  };

  const validateRequiredSelect = (el, msg) => setValidity(el, Boolean((el?.value || '').trim()), msg);

  const validateCredit = () => {
    const ok = creditRadios.some((r) => r.checked);
    creditError?.classList.toggle('d-none', ok);
    return ok;
  };

  const clearLoading = () => {
    if (submitButton) submitButton.disabled = false;
    spinner?.classList.add('d-none');
    if (buttonText) buttonText.innerHTML = '<i class="fa-solid fa-bolt"></i> Run Risk Assessment';
    overlay?.classList.add('d-none');
  };

  const setLoading = () => {
    if (submitButton) submitButton.disabled = true;
    spinner?.classList.remove('d-none');
    if (buttonText) buttonText.textContent = 'Evaluating…';
    overlay?.classList.remove('d-none');
  };

  // Fill realistic dataset-scale sample values for quick exploration
  loadSampleBtn?.addEventListener('click', () => {
    fields.ApplicantName.value = 'Jordan Lee';
    fields.EmailAddress.value = '';
    fields.PhoneNumber.value = '';
    fields.Age.value = '34';
    fields.Gender.value = 'Male';
    fields.Married.value = 'Yes';
    fields.Dependents.value = '1';
    fields.Education.value = 'Graduate';
    fields.Self_Employed.value = 'No';
    fields.Property_Area.value = 'Semiurban';
    fields.ApplicantIncome.value = '5800';
    fields.CoapplicantIncome.value = '1900';
    fields.LoanAmount.value = '145';
    fields.Loan_Amount_Term.value = '360';
    const goodRadio = document.getElementById('CreditGood');
    if (goodRadio) goodRadio.checked = true;
    if (fields.confirmationCheck) fields.confirmationCheck.checked = true;
    creditError?.classList.add('d-none');
    summary?.classList.add('d-none');
    updatePreview();
  });

  ['input', 'change'].forEach((evt) => {
    fields.ApplicantIncome?.addEventListener(evt, updatePreview);
    fields.CoapplicantIncome?.addEventListener(evt, updatePreview);
    fields.LoanAmount?.addEventListener(evt, updatePreview);
    fields.Loan_Amount_Term?.addEventListener(evt, updatePreview);
  });

  creditRadios.forEach((r) => r.addEventListener('change', validateCredit));

  form.addEventListener('submit', (event) => {
    const errors = [];
    if (!validateOptionalEmail()) errors.push('Valid email address');
    if (!validateOptionalPhone()) errors.push('10-digit phone number');
    if (!validateOptionalAge()) errors.push('Age between 18 and 80');
    if (!validateRequiredSelect(fields.Gender, 'Select gender.')) errors.push('Gender');
    if (!validateRequiredSelect(fields.Married, 'Select marital status.')) errors.push('Marital Status');
    if (!validateRequiredSelect(fields.Dependents, 'Select dependents.')) errors.push('Dependents');
    if (!validateRequiredSelect(fields.Education, 'Select education.')) errors.push('Education');
    if (!validateRequiredSelect(fields.Self_Employed, 'Select employment status.')) errors.push('Self Employed');
    if (!validateRequiredSelect(fields.Property_Area, 'Select property area.')) errors.push('Property Area');
    if (!validateNumber(fields.ApplicantIncome, 0, true, 'Applicant income must be > 0.')) errors.push('Applicant Income');
    if (!validateNumber(fields.CoapplicantIncome, 0, false, 'Co-applicant income must be ≥ 0.')) errors.push('Co-applicant Income');
    if (!validateNumber(fields.LoanAmount, 0, true, 'Loan amount must be > 0.')) errors.push('Loan Amount');
    if (!validateRequiredSelect(fields.Loan_Amount_Term, 'Select repayment term.')) errors.push('Repayment Term');
    if (!validateCredit()) errors.push('Credit History');

    if (fields.confirmationCheck && !fields.confirmationCheck.checked) {
      fields.confirmationCheck.classList.add('is-invalid');
      errors.push('Confirmation checkbox');
    } else {
      fields.confirmationCheck?.classList.remove('is-invalid');
    }

    if (errors.length > 0) {
      event.preventDefault();
      if (summary) {
        summary.innerHTML = `<strong>Please complete or correct:</strong> ${errors.join(', ')}.`;
        summary.classList.remove('d-none');
      }
      form.querySelector('.is-invalid')?.focus();
      return;
    }

    summary?.classList.add('d-none');
    setLoading();
  });

  form.addEventListener('reset', () => {
    window.setTimeout(() => {
      summary?.classList.add('d-none');
      creditError?.classList.add('d-none');
      form.querySelectorAll('.is-valid, .is-invalid').forEach((el) => el.classList.remove('is-valid', 'is-invalid'));
      clearLoading();
      updatePreview();
    }, 0);
  });

  window.addEventListener('pageshow', clearLoading);

  // Initialize Bootstrap tooltips once
  if (typeof bootstrap !== 'undefined' && bootstrap.Tooltip) {
    document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach((el) => new bootstrap.Tooltip(el));
  }

  updatePreview();
})();
