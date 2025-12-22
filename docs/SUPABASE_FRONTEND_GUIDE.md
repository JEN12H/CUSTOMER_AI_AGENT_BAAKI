# Supabase Database Documentation for Frontend Team

This document explains the database schema and API endpoints for the Customer AI Agent system.

## 📋 Overview

The system uses **Supabase** (PostgreSQL) to store:
- **Customers** - Customer information
- **Customer Queries** - All interactions/questions from customers
- **Support Tickets** - Tickets generated for high-priority issues
- **Ticket Comments** - Updates/communication on tickets

---

## 🔐 Connection Details

Your Supabase credentials (get from project settings):

```env
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_ANON_KEY=your-anon-key-here
```

### JavaScript/TypeScript Client Setup

```bash
npm install @supabase/supabase-js
```

```typescript
import { createClient } from '@supabase/supabase-js'

const supabase = createClient(
  process.env.SUPABASE_URL!,
  process.env.SUPABASE_ANON_KEY!
)
```

---

## 📊 Database Schema

### 1. `customers` Table

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `email` | VARCHAR(255) | Unique customer email |
| `name` | VARCHAR(255) | Customer name |
| `phone` | VARCHAR(50) | Phone number |
| `created_at` | TIMESTAMP | Creation time |
| `updated_at` | TIMESTAMP | Last update time |
| `metadata` | JSONB | Additional data |

### 2. `customer_queries` Table

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `customer_id` | UUID | FK to customers |
| `query_text` | TEXT | Customer's question |
| `response_text` | TEXT | AI-generated response |
| `confidence_score` | FLOAT | Model confidence (0-1) |
| `sources` | JSONB | Source docs used |
| `resolved` | BOOLEAN | Is resolved? |
| `priority` | VARCHAR(20) | low/medium/high/critical |
| `category` | VARCHAR(100) | Query category |
| `created_at` | TIMESTAMP | Creation time |
| `resolved_at` | TIMESTAMP | Resolution time |

### 3. `support_tickets` Table

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `ticket_number` | VARCHAR(50) | Auto-generated (TKT-YYYYMMDD-XXXX) |
| `query_id` | UUID | FK to customer_queries |
| `customer_id` | UUID | FK to customers |
| `title` | VARCHAR(255) | Ticket subject |
| `description` | TEXT | Detailed description |
| `priority` | VARCHAR(20) | low/medium/high/critical |
| `status` | VARCHAR(30) | open/in_progress/pending_customer/resolved/closed |
| `assigned_to` | VARCHAR(255) | Assigned agent |
| `category` | VARCHAR(100) | Ticket category |
| `tags` | TEXT[] | Array of tags |
| `created_at` | TIMESTAMP | Creation time |
| `updated_at` | TIMESTAMP | Last update |
| `resolved_at` | TIMESTAMP | Resolution time |

### 4. `ticket_comments` Table

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `ticket_id` | UUID | FK to support_tickets |
| `author` | VARCHAR(255) | Comment author |
| `comment_text` | TEXT | The comment |
| `is_internal` | BOOLEAN | Internal note? |
| `created_at` | TIMESTAMP | Creation time |

---

## 🔌 API Examples (Frontend)

### Get All Open Tickets

```typescript
const { data: tickets, error } = await supabase
  .from('support_tickets')
  .select('*')
  .in('status', ['open', 'in_progress', 'pending_customer'])
  .order('priority', { ascending: false })
  .order('created_at', { ascending: false })

// Returns: Array of tickets, sorted by priority (critical first)
```

### Get Tickets by Priority

```typescript
const { data, error } = await supabase
  .from('support_tickets')
  .select(`
    *,
    customers (name, email),
    customer_queries (query_text, response_text)
  `)
  .eq('priority', 'high')
  .order('created_at', { ascending: false })
  .limit(50)
```

### Get Customer with All Their Queries

```typescript
const { data, error } = await supabase
  .from('customers')
  .select(`
    *,
    customer_queries (*)
  `)
  .eq('email', 'customer@example.com')
  .single()
```

### Get Tickets for a Customer

```typescript
const { data, error } = await supabase
  .from('support_tickets')
  .select(`
    *,
    ticket_comments (*)
  `)
  .eq('customer_id', customerId)
  .order('created_at', { ascending: false })
```

### Update Ticket Status

```typescript
const { data, error } = await supabase
  .from('support_tickets')
  .update({ 
    status: 'in_progress',
    assigned_to: 'Agent Name'
  })
  .eq('id', ticketId)
  .select()
```

### Add Comment to Ticket

```typescript
const { data, error } = await supabase
  .from('ticket_comments')
  .insert({
    ticket_id: ticketId,
    author: 'Agent Name',
    comment_text: 'Working on this issue...',
    is_internal: false
  })
```

### Real-time Subscription (New Tickets)

```typescript
const subscription = supabase
  .channel('new-tickets')
  .on(
    'postgres_changes',
    {
      event: 'INSERT',
      schema: 'public',
      table: 'support_tickets',
      filter: 'priority=in.(high,critical)'
    },
    (payload) => {
      console.log('New high-priority ticket!', payload.new)
      // Show notification, update UI, etc.
    }
  )
  .subscribe()
```

### Dashboard Statistics

```typescript
// Get ticket counts by status
const { data: stats, error } = await supabase
  .rpc('get_ticket_stats')

// Or manually:
const { count: openCount } = await supabase
  .from('support_tickets')
  .select('*', { count: 'exact', head: true })
  .eq('status', 'open')

const { count: criticalCount } = await supabase
  .from('support_tickets')
  .select('*', { count: 'exact', head: true })
  .eq('priority', 'critical')
  .neq('status', 'closed')
```

---

## 🎨 TypeScript Types

```typescript
// types/database.ts

export type Priority = 'low' | 'medium' | 'high' | 'critical'
export type TicketStatus = 'open' | 'in_progress' | 'pending_customer' | 'resolved' | 'closed'

export interface Customer {
  id: string
  email: string
  name?: string
  phone?: string
  created_at: string
  updated_at: string
  metadata: Record<string, any>
}

export interface CustomerQuery {
  id: string
  customer_id?: string
  query_text: string
  response_text?: string
  confidence_score?: number
  sources: Array<{ title: string; url?: string; content: string }>
  resolved: boolean
  priority: Priority
  category?: string
  created_at: string
  resolved_at?: string
}

export interface SupportTicket {
  id: string
  ticket_number: string
  query_id?: string
  customer_id?: string
  title: string
  description: string
  priority: Priority
  status: TicketStatus
  assigned_to?: string
  category?: string
  tags: string[]
  created_at: string
  updated_at: string
  resolved_at?: string
}

export interface TicketComment {
  id: string
  ticket_id: string
  author: string
  comment_text: string
  is_internal: boolean
  created_at: string
}

// With relations
export interface TicketWithDetails extends SupportTicket {
  customers?: Customer
  customer_queries?: CustomerQuery
  ticket_comments?: TicketComment[]
}
```

---

## 🚀 Quick Start for Frontend

1. **Install Supabase client**:
   ```bash
   npm install @supabase/supabase-js
   ```

2. **Create `.env.local`**:
   ```env
   NEXT_PUBLIC_SUPABASE_URL=your-project-url
   NEXT_PUBLIC_SUPABASE_ANON_KEY=your-anon-key
   ```

3. **Create Supabase client** (`lib/supabase.ts`):
   ```typescript
   import { createClient } from '@supabase/supabase-js'
   
   export const supabase = createClient(
     process.env.NEXT_PUBLIC_SUPABASE_URL!,
     process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!
   )
   ```

4. **Use in components**:
   ```typescript
   import { supabase } from '@/lib/supabase'
   
   // Fetch tickets
   const fetchTickets = async () => {
     const { data, error } = await supabase
       .from('support_tickets')
       .select('*, customers(*)')
       .order('created_at', { ascending: false })
     
     return data
   }
   ```

---

## 📞 Contact

For questions about the backend API or database schema, contact the backend team.

For Supabase dashboard access, ask for an invite to the Supabase project.
