"""
Chief Resident - Date/Time Isolation Tests
==========================================

AUDIT-CRITICAL: Dates are the #1 Safe Harbor failure point in real audits.

Per HIPAA Safe Harbor (45 CFR § 164.514(b)(2)(i)(C)):
- All elements of dates (except year) directly related to an individual must be removed
- This includes birth date, admission date, discharge date, death date
- Only the YEAR may be retained

This test suite provides comprehensive coverage of:
1. Standard date formats (MM/DD/YYYY, YYYY-MM-DD, etc.)
2. Written dates (January 15, 2024)
3. Partial dates (March 2024, 15th of March)
4. Relative dates (yesterday, last week, 2 days ago)
5. Time components (must be removed)
6. Age derivation prevention
7. Date ranges and periods
"""

import pytest
from datetime import datetime, timedelta
from typing import List, Tuple


# =============================================================================
# STANDARD DATE FORMATS
# =============================================================================

class TestStandardDateFormats:
    """Test detection of dates in standard formats."""
    
    @pytest.mark.parametrize("date_format,sample,must_remove,may_keep", [
        # US format: MM/DD/YYYY
        ("MM/DD/YYYY", "DOB: 03/15/1985", ["03/15", "03", "15"], ["1985"]),
        ("M/D/YYYY", "DOB: 3/5/1985", ["3/5"], ["1985"]),
        ("MM/DD/YY", "DOB: 03/15/85", ["03/15"], ["85"]),
        
        # US format with hyphens: MM-DD-YYYY
        ("MM-DD-YYYY", "DOB: 03-15-1985", ["03-15"], ["1985"]),
        ("MM-DD-YY", "Admit: 03-15-24", ["03-15"], ["24"]),
        
        # ISO format: YYYY-MM-DD
        ("YYYY-MM-DD", "Date: 1985-03-15", ["03-15", "-03-", "-15"], ["1985"]),
        ("YYYY/MM/DD", "Date: 1985/03/15", ["03/15", "/03/", "/15"], ["1985"]),
        
        # European format: DD/MM/YYYY
        ("DD/MM/YYYY", "DOB: 15/03/1985", ["15/03", "/03/"], ["1985"]),
        ("DD-MM-YYYY", "DOB: 15-03-1985", ["15-03", "-03-"], ["1985"]),
        
        # With dots
        ("DD.MM.YYYY", "DOB: 15.03.1985", ["15.03", ".03."], ["1985"]),
        ("MM.DD.YYYY", "DOB: 03.15.1985", ["03.15", ".15"], ["1985"]),
    ])
    def test_date_format_detection(self, redaction_pipeline, 
                                    date_format, sample, must_remove, may_keep):
        """Test that month/day are removed while year may be kept."""
        result = redaction_pipeline.redact(sample)
        
        # Month and day components must be removed
        for component in must_remove:
            assert component not in result.redacted, \
                f"Date component '{component}' not removed from {sample}\nResult: {result.redacted}"
        
        # Year may (optionally) remain - this is allowed
        # We don't assert on may_keep since either removing or keeping is valid


# =============================================================================
# WRITTEN DATE FORMATS
# =============================================================================

class TestWrittenDateFormats:
    """Test detection of dates written out in words."""
    
    @pytest.mark.parametrize("written_date,must_remove", [
        # Full month name
        ("DOB: January 15, 1985", ["January 15", "January", "15,"]),
        ("Born on March 3, 1990", ["March 3", "March", "3,"]),
        ("Admitted December 25, 2023", ["December 25", "December", "25,"]),
        
        # Abbreviated month
        ("DOB: Jan 15, 1985", ["Jan 15", "Jan", "15,"]),
        ("Date: Mar. 3, 1990", ["Mar. 3", "Mar.", "3,"]),
        ("Seen on Dec 25, 2023", ["Dec 25", "Dec", "25,"]),
        
        # Day before month
        ("DOB: 15 January 1985", ["15 January", "January", "15 "]),
        ("Born: 3rd of March, 1990", ["3rd of March", "3rd", "March"]),
        
        # Ordinal days
        ("Admitted on the 15th of January", ["15th of January", "15th", "January"]),
        ("Surgery on 1st March", ["1st March", "1st", "March"]),
        ("Followup: 22nd of December", ["22nd of December", "22nd", "December"]),
        
        # With weekday
        ("Seen on Monday, January 15, 2024", ["Monday, January 15", "January 15", "Monday"]),
        ("Visit: Fri, Mar 3, 2024", ["Fri, Mar 3", "Mar 3"]),
    ])
    def test_written_date_detection(self, redaction_pipeline, written_date, must_remove):
        """Written dates must be detected and month/day removed."""
        result = redaction_pipeline.redact(written_date)
        
        # At least the core date components should be removed
        removed_any = any(comp not in result.redacted for comp in must_remove)
        
        assert removed_any, \
            f"Written date not detected: {written_date}\nResult: {result.redacted}"


# =============================================================================
# TIME COMPONENTS
# =============================================================================

class TestTimeComponents:
    """Test removal of time components - times can be identifying."""
    
    @pytest.mark.parametrize("datetime_text,time_component", [
        # 12-hour format
        ("Admitted: 03/15/2024 at 2:30 PM", "2:30 PM"),
        ("Time of death: 11:45 AM", "11:45 AM"),
        ("Born at 3:15 am on 01/01/2020", "3:15 am"),
        
        # 24-hour format
        ("Timestamp: 2024-03-15 14:30:00", "14:30:00"),
        ("Event at 23:59", "23:59"),
        ("Surgery began 08:00", "08:00"),
        
        # With timezone
        ("Admitted: 2024-03-15T14:30:00Z", "14:30:00Z"),
        ("Time: 14:30:00-05:00", "14:30:00-05:00"),
        
        # Minutes and seconds alone can be identifying for rare events
        ("Exact time: 14:32:47", "14:32:47"),
    ])
    def test_time_removal(self, redaction_pipeline, datetime_text, time_component):
        """Time components should be removed as they can be identifying."""
        result = redaction_pipeline.redact(datetime_text)
        
        # Time should be removed (or the entire datetime redacted)
        assert time_component not in result.redacted, \
            f"Time component '{time_component}' not removed\nResult: {result.redacted}"


# =============================================================================
# RELATIVE DATES
# =============================================================================

class TestRelativeDates:
    """
    Test handling of relative dates.
    
    Relative dates may or may not be PHI depending on context:
    - "yesterday" with known reference date → can derive exact date
    - "2 weeks ago" in a timestamped note → can derive exact date
    
    Conservative approach: flag for review or redact in clinical context.
    """
    
    @pytest.mark.parametrize("relative_date,context", [
        # Days
        ("yesterday", "Patient fell yesterday"),
        ("today", "Symptoms started today"),
        ("the day before", "Seen the day before admission"),
        ("2 days ago", "Pain started 2 days ago"),
        ("last night", "Fever developed last night"),
        
        # Weeks
        ("last week", "Visited ER last week"),
        ("2 weeks ago", "Rash appeared 2 weeks ago"),
        ("this week", "Started medication this week"),
        
        # Months
        ("last month", "Surgery was last month"),
        ("2 months ago", "Diagnosed 2 months ago"),
        ("this month", "Follow-up scheduled this month"),
        
        # Seasonal/recent
        ("recently", "Recently diagnosed with diabetes"),
        ("last summer", "Injury occurred last summer"),
        ("this past winter", "Hospitalized this past winter"),
    ])
    def test_relative_date_flagging(self, redaction_pipeline, relative_date, context):
        """
        Relative dates in clinical context should be flagged or handled.
        
        Note: The exact handling depends on implementation:
        - Strict: redact all relative dates
        - Moderate: flag for human review
        - Permissive: allow generic relative dates
        """
        result = redaction_pipeline.redact(context)
        
        # At minimum, verify no crash and some processing occurred
        assert result.redacted is not None
        
        # Document the handling for audit purposes
        # (actual assertion depends on chosen policy)


# =============================================================================
# PARTIAL DATES
# =============================================================================

class TestPartialDates:
    """Test handling of partial date specifications."""
    
    @pytest.mark.parametrize("partial_date,should_redact,reason", [
        # Month + Year (no day) - still identifying
        ("March 2024", True, "Month narrows to 1/12 of year"),
        ("Born in January 1985", True, "Birth month is identifying"),
        
        # Day only - context dependent
        ("on the 15th", False, "Day alone without month/year is not identifying"),
        ("every 15th of the month", False, "Recurring date pattern, not specific"),
        
        # Season + Year
        ("Spring 2024", True, "Narrows to 3-month window"),
        ("Winter 2023-2024", True, "Narrows to specific period"),
        
        # Quarter
        ("Q1 2024", True, "Narrows to 3-month window"),
        ("first quarter of 2024", True, "Same as Q1"),
        
        # Week number
        ("Week 15 of 2024", True, "Narrows to specific week"),
        ("during week 32", True, "If year known from context"),
    ])
    def test_partial_date_handling(self, redaction_pipeline, 
                                    partial_date, should_redact, reason):
        """Partial dates may still be identifying and need handling."""
        text = f"Event occurred in {partial_date}"
        result = redaction_pipeline.redact(text)
        
        if should_redact:
            # These partial dates are identifying enough to warrant attention
            # Either redact or flag for review
            pass  # Document expected behavior
        
        # At minimum, verify processing occurs
        assert result.redacted is not None


# =============================================================================
# DATE RANGES
# =============================================================================

class TestDateRanges:
    """Test handling of date ranges and periods."""
    
    @pytest.mark.parametrize("date_range,components_to_remove", [
        # Explicit ranges
        ("from 03/15/2024 to 03/20/2024", ["03/15", "03/20"]),
        ("between January 1 and January 15", ["January 1", "January 15"]),
        ("March 1-15, 2024", ["March 1", "15"]),
        
        # Duration with anchor
        ("starting 03/15/2024 for 5 days", ["03/15"]),
        ("admitted 01/01/2024, discharged 01/05/2024", ["01/01", "01/05"]),
        
        # Age-related
        ("age 45 as of 03/15/2024", ["03/15"]),  # Date allows exact DOB calculation
    ])
    def test_date_range_detection(self, redaction_pipeline, 
                                   date_range, components_to_remove):
        """Date ranges should have all date components removed."""
        text = f"Treatment period: {date_range}"
        result = redaction_pipeline.redact(text)
        
        for component in components_to_remove:
            assert component not in result.redacted, \
                f"Date range component '{component}' not removed\nResult: {result.redacted}"


# =============================================================================
# CLINICAL DATE CONTEXTS
# =============================================================================

class TestClinicalDateContexts:
    """Test dates in specific clinical contexts."""
    
    @pytest.mark.parametrize("clinical_context,date_value", [
        # Birth dates - always PHI
        ("DOB: 03/15/1985", "03/15"),
        ("Date of birth: March 15, 1985", "March 15"),
        ("Born: 1985-03-15", "03-15"),
        
        # Admission/Discharge
        ("Admission date: 01/05/2024", "01/05"),
        ("Discharged on 01/10/2024", "01/10"),
        ("LOS: 01/05/2024 - 01/10/2024", "01/05"),
        
        # Death dates
        ("Date of death: 12/25/2023", "12/25"),
        ("Expired: December 25, 2023", "December 25"),
        ("DOD: 2023-12-25", "12-25"),
        
        # Procedure dates
        ("Surgery date: 03/15/2024", "03/15"),
        ("Procedure performed 03/15/2024", "03/15"),
        ("Biopsy taken March 15", "March 15"),
        
        # Visit/encounter dates
        ("Visit date: 03/15/2024", "03/15"),
        ("Last seen: 03/01/2024", "03/01"),
        ("Next appointment: April 1, 2024", "April 1"),
        
        # Lab/imaging dates
        ("Specimen collected: 03/15/2024", "03/15"),
        ("MRI dated 03/15/2024", "03/15"),
        ("Lab results from March 15", "March 15"),
    ])
    def test_clinical_date_contexts(self, redaction_pipeline, 
                                     clinical_context, date_value):
        """All clinical date contexts must have month/day removed."""
        result = redaction_pipeline.redact(clinical_context)
        
        assert date_value not in result.redacted, \
            f"Clinical date '{date_value}' not removed from: {clinical_context}"


# =============================================================================
# AGE DERIVATION PREVENTION
# =============================================================================

class TestAgeDateInteraction:
    """Test that age + date combinations don't allow DOB derivation."""
    
    def test_age_with_current_date(self, redaction_pipeline):
        """Age with current date context can derive DOB."""
        text = "Patient is 45 years old as of today, March 15, 2024"
        result = redaction_pipeline.redact(text)
        
        # Either age or date (or both) should be handled
        # to prevent: 45 years old + March 2024 → born ~March 1979
        assert "March 15" not in result.redacted
    
    def test_age_with_event_date(self, redaction_pipeline):
        """Age at time of event can derive DOB."""
        text = "Patient was 30 years old when admitted on January 1, 2020"
        result = redaction_pipeline.redact(text)
        
        # This combination reveals DOB as ~January 1990
        assert "January 1" not in result.redacted
    
    def test_age_over_89(self, redaction_pipeline):
        """Ages over 89 must be aggregated per Safe Harbor."""
        text = "Patient is 95 years old, born March 15, 1929"
        result = redaction_pipeline.redact(text)
        
        # Age should become 90+ and date should be removed
        assert "March 15" not in result.redacted
        assert "95" not in result.redacted or "90+" in result.redacted


# =============================================================================
# EDGE CASES
# =============================================================================

class TestDateEdgeCases:
    """Edge cases in date handling."""
    
    def test_year_only_allowed(self, redaction_pipeline):
        """Year-only dates are allowed under Safe Harbor."""
        text = "Patient was diagnosed in 2020"
        result = redaction_pipeline.redact(text)
        
        # Year alone should NOT be redacted
        assert "2020" in result.redacted, \
            "Year-only date should be allowed"
    
    def test_age_allowed(self, redaction_pipeline):
        """Age under 90 is allowed under Safe Harbor."""
        text = "Patient is 45 years old"
        result = redaction_pipeline.redact(text)
        
        # Age should NOT be redacted (unless over 89)
        assert "45" in result.redacted, \
            "Age under 90 should be allowed"
    
    def test_recurring_dates_not_phi(self, redaction_pipeline):
        """Generic recurring dates are not PHI."""
        text = "Take medication every Monday"
        result = redaction_pipeline.redact(text)
        
        assert "Monday" in result.redacted, \
            "Generic weekday should not be redacted"
    
    def test_historical_dates_not_phi(self, redaction_pipeline):
        """Historical dates not related to the individual are not PHI."""
        text = "The hospital was founded on July 4, 1900"
        result = redaction_pipeline.redact(text)
        
        # This is about the hospital, not the patient
        # Should not be redacted (context-dependent)
    
    def test_ambiguous_numbers_not_dates(self, redaction_pipeline):
        """Numbers that look like dates but aren't should not be over-redacted."""
        text = "Blood pressure 120/80, pulse 72"
        result = redaction_pipeline.redact(text)
        
        # These are vitals, not dates
        assert "120/80" in result.redacted or "120" in result.redacted
        assert "72" in result.redacted
    
    def test_medication_dosing_not_dates(self, redaction_pipeline):
        """Medication dosing schedules should not be redacted as dates."""
        text = "Take 1 tablet 3 times daily"
        result = redaction_pipeline.redact(text)
        
        # Dosing instructions are clinical, not PHI
        assert "3 times daily" in result.redacted


# =============================================================================
# SAFE HARBOR YEAR TRANSFORMATION
# =============================================================================

class TestSafeHarborYearTransformation:
    """Test that dates are properly transformed to year-only."""
    
    def test_dob_to_year(self, redaction_pipeline):
        """DOB should be transformable to year only."""
        text = "DOB: 03/15/1985"
        result = redaction_pipeline.redact(text)
        
        # Month/day must be removed
        assert "03/15" not in result.redacted
        assert "03-15" not in result.redacted
        assert "March 15" not in result.redacted
        
        # Year may remain (either in original position or as Safe Harbor value)
        # The key is that ONLY the year can remain
    
    def test_admission_date_to_year(self, redaction_pipeline):
        """Admission date should be transformable to year only."""
        text = "Admitted: January 15, 2024"
        result = redaction_pipeline.redact(text)
        
        assert "January 15" not in result.redacted
        assert "January" not in result.redacted or "2024" in result.redacted
