from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import openai
import os
from dotenv import load_dotenv
import re

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

openai.api_key = os.getenv("OPENAI_API_KEY")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    state: str
    businessDetails: dict
    plainProposal: Optional[str] = ""
    styledProposal: Optional[str] = ""

class ChatResponse(BaseModel):
    message: str
    newState: Optional[str] = None
    plainProposal: Optional[str] = None
    styledProposal: Optional[str] = None
    imageUrl: Optional[str] = None
    businessDetails: Optional[dict] = None

def extract_business_info(text):
    """Smart function to extract business details from text"""
    # Use GPT to extract structured info
    try:
        extraction_prompt = f"""Extract business information from this text and return it in this exact format:
BUSINESS_NAME: [extract business/company name]
BUSINESS_TYPE: [extract type like tech startup, restaurant, etc.]
PROPOSAL_TYPE: [extract proposal type like investment, partnership, etc.]
ADDITIONAL_DETAILS: [extract goals, budget, timeline, target audience, etc.]

If any information is missing, write "NOT_FOUND" for that field.

Text: {text}"""

        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an information extraction expert."},
                {"role": "user", "content": extraction_prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        result = response.choices[0].message.content
        
        # Parse the response
        details = {
            "businessName": "",
            "businessType": "",
            "proposalType": "",
            "additionalDetails": ""
        }
        
        for line in result.split('\n'):
            if 'BUSINESS_NAME:' in line:
                details["businessName"] = line.split('BUSINESS_NAME:')[1].strip()
            elif 'BUSINESS_TYPE:' in line:
                details["businessType"] = line.split('BUSINESS_TYPE:')[1].strip()
            elif 'PROPOSAL_TYPE:' in line:
                details["proposalType"] = line.split('PROPOSAL_TYPE:')[1].strip()
            elif 'ADDITIONAL_DETAILS:' in line:
                details["additionalDetails"] = line.split('ADDITIONAL_DETAILS:')[1].strip()
        
        return details
    except:
        return None

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        last_user_message = request.messages[-1].content
        state = request.state
        business_details = request.businessDetails
        
        new_state = state
        response_message = ""
        plain_proposal = request.plainProposal
        styled_proposal = request.styledProposal
        image_url = None
        updated_details = business_details.copy()

        # Smart extraction on first message
        if state == "intro":
            user_input_lower = last_user_message.lower()
            
            # Check for simple greetings
            if len(last_user_message.strip()) < 15 and any(word in user_input_lower for word in ['hi', 'hello', 'hey']):
                response_message = "Hello! I'm Lilly, your business proposal specialist. I'm here to help you create professional business proposals.\n\nYou can either:\n1. Tell me your business name step-by-step\n2. Give me all details at once (business name, type, proposal type, goals, budget, etc.)\n\nWhat would you like to do?"
                new_state = "intro"
            else:
                # Try smart extraction
                extracted = extract_business_info(last_user_message)
                
                if extracted and extracted["businessName"] != "NOT_FOUND" and extracted["businessType"] != "NOT_FOUND":
                    # Found enough info, generate proposal
                    updated_details = extracted
                    
                    # Check what's missing
                    missing = []
                    if extracted["proposalType"] == "NOT_FOUND" or not extracted["proposalType"]:
                        missing.append("proposal type (investment, partnership, project, etc.)")
                    if extracted["additionalDetails"] == "NOT_FOUND" or len(extracted["additionalDetails"]) < 20:
                        missing.append("additional details (goals, budget, timeline)")
                    
                    if missing:
                        new_state = "collecting"
                        response_message = f"Great! I found:\n- Business: {extracted['businessName']}\n- Type: {extracted['businessType']}\n\nI still need: {', '.join(missing)}\n\nPlease provide these details."
                    else:
                        # Generate proposal directly
                        new_state = "generating"
                        response_message = "Perfect! I have all the information. Creating your proposal now..."
                        
                        # Generate plain proposal
                        plain_prompt = f"""Create a professional business proposal in PLAIN TEXT format (no HTML, no markdown) based on:

Business Name: {extracted['businessName']}
Business Type: {extracted['businessType']}
Proposal Type: {extracted['proposalType']}
Additional Details: {extracted['additionalDetails']}

Include these sections with clear headings:
1. EXECUTIVE SUMMARY
2. COMPANY OVERVIEW
3. PROBLEM STATEMENT / OPPORTUNITY
4. PROPOSED SOLUTION
5. IMPLEMENTATION PLAN
6. BUDGET & TIMELINE
7. BENEFITS & VALUE PROPOSITION
8. CONCLUSION & CALL TO ACTION

Use only plain text with section titles in CAPS. Make it professional, detailed, clear, and persuasive. Include specific details and make it at least 800 words."""

                        completion = openai.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[
                                {"role": "system", "content": "You are a professional business proposal writer. Create detailed, comprehensive proposals."},
                                {"role": "user", "content": plain_prompt}
                            ],
                            temperature=0.7,
                            max_tokens=3000
                        )

                        plain_proposal = completion.choices[0].message.content
                        new_state = "preview_plain"
                        response_message = "✅ Your proposal is ready! Please review it in the preview panel.\n\nWould you like me to:\n1. Add professional styling with CSS\n2. Generate an image for the proposal\n3. Edit the content\n\nOr just say 'all' to do everything at once!"
                else:
                    # Not enough info, ask for business name
                    updated_details["businessName"] = last_user_message
                    new_state = "collecting"
                    response_message = "Great! Now, could you tell me what type of business this is? (e.g., tech startup, restaurant, consulting firm, etc.)"
        
        elif state == "collecting":
            # Continue collecting missing info
            if not business_details.get("businessType"):
                updated_details["businessType"] = last_user_message
                response_message = "Perfect! What type of proposal do you need? (e.g., investment proposal, partnership proposal, project proposal, sales proposal)"
            elif not business_details.get("proposalType"):
                updated_details["proposalType"] = last_user_message
                response_message = "Excellent! Please provide any additional details about your proposal - target audience, goals, budget range, timeline, or any specific information you'd like included."
            elif not business_details.get("additionalDetails"):
                updated_details["additionalDetails"] = last_user_message
                new_state = "generating"
                response_message = "Thank you! Creating your proposal now..."

                # Generate plain proposal
                plain_prompt = f"""Create a professional business proposal in PLAIN TEXT format (no HTML, no markdown) based on:

Business Name: {updated_details['businessName']}
Business Type: {updated_details['businessType']}
Proposal Type: {updated_details['proposalType']}
Additional Details: {updated_details['additionalDetails']}

Include these sections with clear headings:
1. EXECUTIVE SUMMARY
2. COMPANY OVERVIEW
3. PROBLEM STATEMENT / OPPORTUNITY
4. PROPOSED SOLUTION
5. IMPLEMENTATION PLAN
6. BUDGET & TIMELINE
7. BENEFITS & VALUE PROPOSITION
8. CONCLUSION & CALL TO ACTION

Use only plain text with section titles in CAPS. Make it professional, detailed, clear, and persuasive. Include specific details and make it at least 800 words."""

                completion = openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a professional business proposal writer. Create detailed, comprehensive proposals."},
                        {"role": "user", "content": plain_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=3000
                )

                plain_proposal = completion.choices[0].message.content
                new_state = "preview_plain"
                response_message = "✅ Your proposal is ready! Review it in the preview panel.\n\nWould you like me to:\n1. Add professional styling with CSS\n2. Generate an image\n3. Edit the content\n\nOr say 'all' to do everything!"
        
        elif state == "preview_plain":
            user_input_lower = last_user_message.lower()
            
            if "all" in user_input_lower or "everything" in user_input_lower or "sab" in user_input_lower:
                new_state = "styling"
                response_message = "Perfect! Doing everything:\n✓ Adding CSS styling\n✓ Generating business image\n\nPlease wait..."

                # Generate styled HTML
                style_prompt = f"""Convert this plain text proposal into a beautifully styled HTML document with inline CSS:

{plain_proposal}

Requirements:
- Professional cover page with large business name and attractive header
- Modern, clean corporate design with good color scheme (blues, purples, or professional colors)
- Proper typography with different font sizes for headers
- Well-spaced sections with clear visual hierarchy
- Use borders, subtle shadows, and background colors for sections
- Professional layout with padding and margins
- Include a footer
- Make it print-ready and visually appealing
- ALL content must be included, don't skip any sections
- Use inline CSS only

Return ONLY the complete HTML with inline styles. Include ALL sections from the original proposal."""

                completion = openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a professional web designer. Create beautiful, complete HTML documents with inline CSS. Never skip content."},
                        {"role": "user", "content": style_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=4000
                )

                styled_proposal = completion.choices[0].message.content
                
                # Generate image
                try:
                    image_prompt = f"Professional business proposal cover image for {updated_details['businessName']}, a {updated_details['businessType']}. Modern, corporate, high-quality, professional design."
                    
                    image_response = openai.images.generate(
                        model="dall-e-3",
                        prompt=image_prompt,
                        size="1024x1024",
                        quality="standard",
                        n=1,
                    )
                    image_url = image_response.data[0].url
                    response_message = "✅ All done!\n✓ Professional styling added\n✓ Business image generated\n\nYour proposal is ready to download!"
                except:
                    response_message = "✅ Styling complete! (Image generation skipped)\n\nYour proposal is ready to download!"
                
                new_state = "preview_styled"
            
            elif "style" in user_input_lower or "css" in user_input_lower or "design" in user_input_lower or "1" in user_input_lower:
                new_state = "styling"
                response_message = "Adding professional styling..."

                style_prompt = f"""Convert this plain text proposal into a beautifully styled HTML document with inline CSS:

{plain_proposal}

Requirements:
- Professional cover page with business name
- Modern corporate design
- Good typography and color scheme
- Well-spaced sections
- Include ALL content from original
- Use inline CSS only

Return ONLY complete HTML. Don't skip any sections."""

                completion = openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a professional web designer. Create complete HTML documents."},
                        {"role": "user", "content": style_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=4000
                )

                styled_proposal = completion.choices[0].message.content
                new_state = "preview_styled"
                response_message = "✅ Styling complete! Preview your styled proposal and download when ready."
            
            elif "image" in user_input_lower or "2" in user_input_lower:
                response_message = "Describe the image you want, or say 'default' for automatic generation."
                new_state = "generate_image"
            
            elif "edit" in user_input_lower or "3" in user_input_lower:
                response_message = "What would you like me to change?"
                new_state = "editing"
            
            else:
                response_message = "Please choose:\n1. Add styling\n2. Generate image\n3. Edit content\n\nOr say 'all' for everything!"
        
        elif state == "generate_image":
            try:
                if "default" in last_user_message.lower() or len(last_user_message) < 10:
                    image_prompt = f"Professional business proposal cover for {updated_details['businessName']}, {updated_details['businessType']}. Corporate, modern."
                else:
                    image_prompt = f"Professional business image: {last_user_message}. Corporate, high-quality."
                
                image_response = openai.images.generate(
                    model="dall-e-3",
                    prompt=image_prompt,
                    size="1024x1024",
                    quality="standard",
                    n=1,
                )
                image_url = image_response.data[0].url
                response_message = "✅ Image generated! Would you like to add styling now?"
                new_state = "preview_plain"
            except Exception as e:
                response_message = f"Image generation failed. Continue with styling?"
                new_state = "preview_plain"
        
        elif state == "editing":
            edit_prompt = f"""User wants to modify the proposal. Request: "{last_user_message}"

Current proposal:
{plain_proposal}

Provide updated PLAIN TEXT proposal with the requested changes. Keep all sections."""

            completion = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a professional editor."},
                    {"role": "user", "content": edit_prompt}
                ],
                temperature=0.7,
                max_tokens=3000
            )

            plain_proposal = completion.choices[0].message.content
            response_message = "✅ Updated! Review the changes.\n\nReady to add styling?"
            new_state = "preview_plain"
        
        elif state == "preview_styled":
            user_input_lower = last_user_message.lower()
            
            if "edit" in user_input_lower or "change" in user_input_lower:
                response_message = "What changes would you like?"
                new_state = "editing_styled"
            elif "image" in user_input_lower:
                response_message = "Describe the image you want."
                new_state = "generate_image_styled"
            else:
                response_message = "Your proposal is ready! Download it using the button below."
                new_state = "complete"
        
        elif state == "editing_styled":
            # Edit and restyle
            edit_prompt = f"""Edit based on: "{last_user_message}"

{plain_proposal}

Provide updated PLAIN TEXT."""

            completion = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": "Professional editor."}, {"role": "user", "content": edit_prompt}],
                temperature=0.7,
                max_tokens=3000
            )
            plain_proposal = completion.choices[0].message.content
            
            # Restyle
            completion2 = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": "Professional designer."}, {"role": "user", "content": f"Convert to styled HTML with inline CSS:\n\n{plain_proposal}"}],
                temperature=0.7,
                max_tokens=4000
            )
            styled_proposal = completion2.choices[0].message.content
            response_message = "✅ Updated and re-styled!"
            new_state = "preview_styled"
        
        elif state == "generate_image_styled":
            try:
                image_response = openai.images.generate(
                    model="dall-e-3",
                    prompt=f"Professional business image: {last_user_message}. Corporate.",
                    size="1024x1024",
                    quality="standard",
                    n=1,
                )
                image_url = image_response.data[0].url
                response_message = "✅ Image generated!"
                new_state = "preview_styled"
            except:
                response_message = "Image failed. Proposal is ready to download!"
                new_state = "preview_styled"
        
        elif state == "complete":
            if any(word in last_user_message.lower() for word in ['new', 'another', 'create']):
                updated_details = {"businessName": '', "businessType": '', "proposalType": '', "additionalDetails": ''}
                plain_proposal = ""
                styled_proposal = ""
                new_state = "intro"
                response_message = "Let's create a new proposal! Tell me your business name or give me all details at once."
            else:
                response_message = "Need another proposal? Just say 'create new proposal'!"

        return ChatResponse(
            message=response_message,
            newState=new_state,
            plainProposal=plain_proposal if plain_proposal else None,
            styledProposal=styled_proposal if styled_proposal else None,
            imageUrl=image_url,
            businessDetails=updated_details
        )

    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Lilly AI Proposal Writer v3 - Smart Edition"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)